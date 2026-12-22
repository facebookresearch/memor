# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone CuTe DSL exact FP16/BF16 radix top-K block selector.

Uses pure ``cutlass.cute`` primitives (zero external kernel-library wrappers):

- Rows up to ``FAST_STRIPES * 256`` (4,096) columns run a single warp-per-row
  two-pass 8-bit radix selector (:class:`_WarpRadixSelector`) keeping packed
  16-bit ordered keys in shared memory.
- Wider rows up to ``MAX_COLUMNS`` (65,536) columns run exact column-chunked
  warp selection followed by a candidate warp selection (:func:`_select_wide_rows`).
- Long rows above ``MAX_COLUMNS`` columns run a bounded-storage 3-pass streaming
  CTA radix selector (:class:`_StreamingRadixSelector`).

All paths implement the exact IEEE 16-bit ordered key total order:
``NaN > +inf > finite > +0 > -0 > -inf``. Ties deterministically prefer lower
column IDs, and selected ``-inf`` entries become ``-1``. Output slots are
unordered (column-ascending for ``G <= MAX_COLUMNS``).
"""

import importlib.util
import os
from typing import Any

import torch
from torch import Tensor

try:
    import cutlass
    from cutlass import BFloat16, Float16, Int32, Int64, Uint16, Uint32, cute

    _HAS_CUTLASS = (
        hasattr(cute, "compile")
        and hasattr(cute, "runtime")
        and hasattr(cute.runtime, "make_fake_stream")
        and importlib.util.find_spec("tvm_ffi") is not None
    )
except ImportError:  # pragma: no cover - optional CuTe DSL acceleration
    cutlass = None
    cute = None
    BFloat16 = Float16 = Int32 = Int64 = Uint16 = Uint32 = None
    _HAS_CUTLASS = False

_CUTE_SELECTOR_CAPABILITIES = ((8, 0), (9, 0), (10, 3), (12, 0))

# One warp launch covers rows of at most FAST_STRIPES * 256 columns (8 KiB of
# shared keys per warp); wider rows run as column chunks of at most that width.
FAST_STRIPES = 16
# Widest row handled by chunked warp selection: at most 16 chunks, so the
# candidate selection reads at most 16 * 128 = 2048 candidates per row.
MAX_COLUMNS = 65536

_ROWS_PER_CTA = 8
_REPLICAS = 1
_COUNTERS = 256 * _REPLICAS
_LOCATED_WORDS = 3
_PAIRS_PER_STRIPE = 4

_WARP_CACHE: dict[tuple[Any, ...], Any] = {}
_LONG_CACHE: dict[tuple[Any, ...], Any] = {}


def cute_selector_available(device: torch.device) -> bool:
    """Return True when the standalone CuTe DSL radix selector can run on ``device``."""
    if not _HAS_CUTLASS:
        return False
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(device) in _CUTE_SELECTOR_CAPABILITIES


if _HAS_CUTLASS:

    def _elem_pointer(x: cute.Tensor, coord: cute.Coord, *, loc=None, ip=None) -> cute.Pointer:
        return x.iterator + cute.crd2idx(coord, x.layout, loc=loc, ip=ip)

    def _make_fake_tensor(
        dtype: Any,
        shape: tuple[Any, ...],
        divisibility: int = 1,
        leading_dim: int = -1,
    ) -> cute.Tensor | None:
        if leading_dim < 0:
            leading_dim = len(shape) + leading_dim
        if dtype is None:
            return None
        stride = tuple(
            cute.sym_int64(divisibility=divisibility) if i != leading_dim else 1
            for i in range(len(shape))
        )
        return cute.runtime.make_fake_tensor(
            dtype, shape, stride=stride, assumed_align=divisibility * dtype.width // 8
        )

    @cute.jit
    def _ordered_key(bits: Uint32, infinity_bits: cutlass.Constexpr[int]) -> Uint32:
        """Map 16-bit FP16/BF16 bit pattern to monotone unsigned order key (0 reserved)."""
        key = (bits ^ Uint32(0xFFFF)) if (bits & Uint32(0x8000)) != 0 else (bits ^ Uint32(0x8000))
        return Uint32(0xFFFF) if (bits & Uint32(0x7FFF)) > Uint32(infinity_bits) else key

    @cute.jit
    def _key_bits(key: Uint32) -> Uint32:
        """Invert ``_ordered_key`` back to 16-bit float bits (canonical NaN for 0xFFFF)."""
        return (key ^ Uint32(0x8000)) if key >= Uint32(0x8000) else (key ^ Uint32(0xFFFF))

    @cute.jit
    def _inclusive_warp_scan(value: Int32) -> Int32:
        """Inclusive prefix sum across 32 lanes of a warp."""
        lane = cute.arch.lane_idx()
        for step in cutlass.range_constexpr(5):
            previous = cute.arch.shuffle_sync_up(value, offset=1 << step, mask_and_clamp=0)
            if lane >= 1 << step:
                value += previous
        return value

    @cute.jit
    def _locate_bin(
        histogram,
        counters: Int32,
        replicas: int,
        rank: Int32,
        located: Int32,
        slot: Int32,
    ) -> None:
        """Locate the descending 8-bit bin holding ``rank``; store (bin, above, equal)."""
        lane = cute.arch.lane_idx()
        counts = cute.make_rmem_tensor((8,), Int32)
        local = Int32(0)
        for offset in cutlass.range_constexpr(8):
            lowest = 255 - 8 * lane - offset
            count = Int32(0)
            for replica in cutlass.range_constexpr(replicas):
                count += histogram[counters + lowest * replicas + replica]
            counts[offset] = count
            local += count
        running = _inclusive_warp_scan(local) - local
        for offset in cutlass.range_constexpr(8):
            count = counts[offset]
            if (running < rank) & (running + count >= rank):
                located[slot] = 255 - 8 * lane - offset
                located[slot + 1] = running
                located[slot + 2] = count
            running += count
        cute.arch.sync_warp()

    class _WarpRadixSelector:
        """Exact top-``width`` warp-per-row selector for rows up to ``stripes * 256`` columns."""

        def __init__(
            self,
            stripes: int,
            width: int,
            infinity_bits: int,
            chunk_output: bool = False,
        ) -> None:
            self.pairs = stripes * _PAIRS_PER_STRIPE
            self.full_pairs = self.pairs - _PAIRS_PER_STRIPE
            self.width = width
            self.infinity_bits = infinity_bits
            self.negative_infinity_key = 0x7FFF ^ infinity_bits
            self.chunk_output = chunk_output

        def _launch(self, scores, selected, selected_bits, column_offset, stream):
            rows = scores.shape[0]
            self.kernel(scores, selected, selected_bits, column_offset).launch(
                grid=((rows + _ROWS_PER_CTA - 1) // _ROWS_PER_CTA, 1, 1),
                block=(_ROWS_PER_CTA * 32, 1, 1),
                stream=stream,
            )

        @cute.jit
        def __call__(self, scores, selected, stream=None):
            self._launch(scores, selected, selected, Int32(0), stream)

        @cute.jit
        def select_chunk(
            self,
            scores,
            selected,
            selected_bits,
            column_offset: Int32,
            stream=None,
        ):
            """Chunk entry: offset IDs and 16-bit score bits of selected columns."""
            self._launch(scores, selected, selected_bits, column_offset, stream)

        @cute.kernel
        def kernel(self, scores, selected, selected_bits, column_offset: Int32):
            warp = cute.arch.warp_idx()
            lane = cute.arch.lane_idx()
            row = cute.arch.block_idx()[0] * _ROWS_PER_CTA + warp
            columns = scores.shape[1].to(Int32)
            last_column = columns - 1
            storage = cutlass.utils.SmemAllocator()
            keys = storage.allocate_tensor(
                Uint32,
                cute.make_layout((_ROWS_PER_CTA * self.pairs * 32,)),
                byte_alignment=16,
            )
            shared = storage.allocate_tensor(
                Int32,
                cute.make_layout((_ROWS_PER_CTA * (_COUNTERS + _LOCATED_WORDS),)),
                byte_alignment=16,
            )
            if row < scores.shape[0]:
                keys_at = warp * self.pairs * 32
                counters = warp * (_COUNTERS + _LOCATED_WORDS)
                slot = counters + _COUNTERS
                for offset in cutlass.range_constexpr(_COUNTERS // 32):
                    shared[counters + offset * 32 + lane] = 0
                cute.arch.sync_warp()

                for chunk in cutlass.range_constexpr(self.full_pairs):
                    column = chunk * 64 + lane * 2
                    key0 = _ordered_key(scores[row, column].to(Uint32), self.infinity_bits)
                    key1 = _ordered_key(scores[row, column + 1].to(Uint32), self.infinity_bits)
                    keys[keys_at + chunk * 32 + lane] = key0 | (key1 << 16)
                    cute.arch.atomic_add(
                        _elem_pointer(
                            shared,
                            (counters + (key0 >> 8).to(Int32) * _REPLICAS + (lane % _REPLICAS),),
                        ),
                        Int32(1),
                    )
                    cute.arch.atomic_add(
                        _elem_pointer(
                            shared,
                            (counters + (key1 >> 8).to(Int32) * _REPLICAS + (lane % _REPLICAS),),
                        ),
                        Int32(1),
                    )
                for chunk in cutlass.range_constexpr(self.full_pairs, self.pairs):
                    column = chunk * 64 + lane * 2
                    valid0 = column <= last_column
                    valid1 = column + 1 <= last_column
                    ordered0 = _ordered_key(
                        scores[row, column if valid0 else last_column].to(Uint32),
                        self.infinity_bits,
                    )
                    ordered1 = _ordered_key(
                        scores[row, column + 1 if valid1 else last_column].to(Uint32),
                        self.infinity_bits,
                    )
                    key0 = ordered0 if valid0 else Uint32(0)
                    key1 = ordered1 if valid1 else Uint32(0)
                    keys[keys_at + chunk * 32 + lane] = key0 | (key1 << 16)
                    cute.arch.atomic_add(
                        _elem_pointer(
                            shared,
                            (counters + (key0 >> 8).to(Int32) * _REPLICAS + (lane % _REPLICAS),),
                        ),
                        Int32(1),
                    )
                    cute.arch.atomic_add(
                        _elem_pointer(
                            shared,
                            (counters + (key1 >> 8).to(Int32) * _REPLICAS + (lane % _REPLICAS),),
                        ),
                        Int32(1),
                    )
                cute.arch.sync_warp()

                _locate_bin(shared, counters, _REPLICAS, Int32(self.width), shared, slot)
                high = shared[slot]
                above_high = shared[slot + 1]

                for offset in cutlass.range_constexpr(256 // 32):
                    shared[counters + offset * 32 + lane] = 0
                cute.arch.sync_warp()

                for chunk in cutlass.range_constexpr(self.pairs):
                    word = keys[keys_at + chunk * 32 + lane]
                    key0 = word & Uint32(0xFFFF)
                    key1 = word >> 16
                    bin0 = (
                        (key0 & Uint32(0xFF)).to(Int32)
                        if (key0 >> 8).to(Int32) == high
                        else Int32(_COUNTERS)
                    )
                    bin1 = (
                        (key1 & Uint32(0xFF)).to(Int32)
                        if (key1 >> 8).to(Int32) == high
                        else Int32(_COUNTERS)
                    )
                    cute.arch.atomic_add(_elem_pointer(shared, (counters + bin0,)), Int32(1))
                    cute.arch.atomic_add(_elem_pointer(shared, (counters + bin1,)), Int32(1))
                cute.arch.sync_warp()

                _locate_bin(shared, counters, 1, Int32(self.width) - above_high, shared, slot)
                threshold = ((high << 8) | shared[slot]).to(Uint32)
                greater_count = above_high + shared[slot + 1]
                ties_needed = Int32(self.width) - greater_count

                out = _elem_pointer(selected, (row, Int32(0)))
                out_bits = None
                if cutlass.const_expr(self.chunk_output):
                    out_bits = _elem_pointer(selected_bits, (row, Int32(0)))
                lower = (Uint32(1) << lane) - Uint32(1)
                filled = Int32(0)
                ties = Int32(0)
                for chunk in cutlass.range_constexpr(self.pairs):
                    word = keys[keys_at + chunk * 32 + lane]
                    key0 = word & Uint32(0xFFFF)
                    key1 = word >> 16
                    column = chunk * 64 + lane * 2
                    is_above0 = key0 > threshold
                    is_above1 = key1 > threshold
                    is_equal0 = key0 == threshold
                    is_equal1 = key1 == threshold
                    above0 = cute.arch.vote_ballot_sync(is_above0)
                    above1 = cute.arch.vote_ballot_sync(is_above1)
                    equal0 = cute.arch.vote_ballot_sync(is_equal0)
                    equal1 = cute.arch.vote_ballot_sync(is_equal1)

                    ahead0 = (
                        filled
                        + cute.arch.popc(above0 & lower).to(Int32)
                        + cute.arch.popc(above1 & lower).to(Int32)
                    )
                    ahead1 = ahead0 + is_above0.to(Int32)
                    before0 = (
                        ties
                        + cute.arch.popc(equal0 & lower).to(Int32)
                        + cute.arch.popc(equal1 & lower).to(Int32)
                    )
                    before1 = before0 + is_equal0.to(Int32)

                    taken0 = is_above0 | (is_equal0 & (before0 < ties_needed))
                    taken1 = is_above1 | (is_equal1 & (before1 < ties_needed))
                    slot0 = ahead0 + (before0 if before0 < ties_needed else ties_needed)
                    slot1 = ahead1 + (before1 if before1 < ties_needed else ties_needed)
                    first_id = column
                    if cutlass.const_expr(self.chunk_output):
                        first_id = column + column_offset
                    if taken0:
                        cute.arch.store(
                            out + slot0,
                            first_id if key0 > Uint32(self.negative_infinity_key) else Int32(-1),
                        )
                        if cutlass.const_expr(self.chunk_output):
                            cute.arch.store(out_bits + slot0, _key_bits(key0).to(Uint16))
                    if taken1:
                        cute.arch.store(
                            out + slot1,
                            first_id + 1
                            if key1 > Uint32(self.negative_infinity_key)
                            else Int32(-1),
                        )
                        if cutlass.const_expr(self.chunk_output):
                            cute.arch.store(out_bits + slot1, _key_bits(key1).to(Uint16))

                    totals = ((ahead1 + is_above1.to(Int32) - filled) << 16) | (
                        before1 + is_equal1.to(Int32) - ties
                    )
                    totals = cute.arch.shuffle_sync(totals, 31)
                    filled += totals >> 16
                    ties += totals & Int32(0xFFFF)

    @cute.jit
    def _inclusive_block_sum(value: Int32, warp_totals: cute.Tensor) -> Int32:
        """Scan one value per thread across a 256-thread CTA."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        for step in cutlass.range_constexpr(5):
            previous = cute.arch.shuffle_sync_up(value, offset=1 << step, mask_and_clamp=0)
            if lane >= 1 << step:
                value += previous
        if lane == 31:
            warp_totals[warp] = value
        cute.arch.sync_threads()
        preceding = Int32(0)
        for other in cutlass.range_constexpr(8):
            if other < warp:
                preceding += warp_totals[other]
        cute.arch.sync_threads()
        return value + preceding

    @cute.jit
    def _ordered_key_at(
        scores: cute.Tensor,
        row: Int64,
        column: Int64,
        check_bounds: cutlass.Constexpr = True,
        nan_bits: cutlass.Constexpr = 0x7F80,
    ) -> Uint32:
        """Map valid 16-bit score at ``(row, column)`` to ordered radix key; padding is 0."""
        key = Uint32(0)
        if not check_bounds or column < scores.shape[1]:
            bits = scores[row, column].bitcast(Uint16).to(Uint32)
            key = (
                (bits ^ Uint32(0xFFFF)) if (bits & Uint32(0x8000)) != 0 else (bits ^ Uint32(0x8000))
            )
            if (bits & Uint32(0x7FFF)) > Uint32(nan_bits):
                key = Uint32(0xFFFF)
        return key

    @cute.jit
    def _load_key_tile(
        scores: cute.Tensor,
        row: Int64,
        tile: Int64,
        keys: cute.Tensor,
        nan_bits: cutlass.Constexpr = 0x7F80,
    ):
        """Load one 4096-column key tile; only the final partial tile checks bounds."""
        if (tile + 1) * keys.shape[0] * 256 <= scores.shape[1]:
            for stripe in cutlass.range_constexpr(keys.shape[0]):
                column = (tile * keys.shape[0] + stripe) * 256 + cute.arch.thread_idx()[0]
                keys[stripe] = _ordered_key_at(
                    scores, row, column, check_bounds=False, nan_bits=nan_bits
                )
        else:
            for stripe in cutlass.range_constexpr(keys.shape[0]):
                column = (tile * keys.shape[0] + stripe) * 256 + cute.arch.thread_idx()[0]
                keys[stripe] = _ordered_key_at(scores, row, column, nan_bits=nan_bits)

    class _StreamingRadixSelector:
        """Bounded-storage 3-pass streaming CTA radix selector for rows > 65,536 columns."""

        def __init__(self, width: int, fp16: bool = False) -> None:
            self.width = width
            self.tile_stripes = 16
            self.nan_bits = 0x7C00 if fp16 else 0x7F80
            self.negative_infinity_key = 0x03FF if fp16 else 0x007F

        @cute.jit
        def __call__(self, scores, selected, stream=None):
            self.kernel(scores, selected).launch(
                grid=(scores.shape[0], 1, 1), block=(256, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, scores, selected):
            row = cute.arch.block_idx()[0].to(Int64)
            thread = cute.arch.thread_idx()[0]
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()
            storage = cutlass.utils.SmemAllocator()
            histogram = storage.allocate_tensor(
                Int32, cute.make_layout((256, 8)), byte_alignment=16
            )
            warp_totals = storage.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
            threshold_data = storage.allocate_tensor(
                Int32, cute.make_layout((4,)), byte_alignment=16
            )
            greater_prefixes = storage.allocate_tensor(
                Int32, cute.make_layout((self.tile_stripes * 8,)), byte_alignment=16
            )
            equal_prefixes = storage.allocate_tensor(
                Int32, cute.make_layout((self.tile_stripes * 8,)), byte_alignment=16
            )
            lower_lanes = (Uint32(1) << lane) - Uint32(1)
            stripes = (scores.shape[1] - 1) // 256 + 1
            tiles = (stripes - 1) // self.tile_stripes + 1
            keys = cute.make_rmem_tensor((self.tile_stripes,), Uint32)

            for digit_pass in cutlass.range_constexpr(2):
                for bin_group in cutlass.range_constexpr(8):
                    histogram[bin_group * 32 + lane, warp] = 0
                cute.arch.sync_threads()
                high_digit = Int32(0)
                if cutlass.const_expr(digit_pass == 1):
                    high_digit = threshold_data[0]
                for tile in cutlass.range(tiles):
                    _load_key_tile(scores, row, tile.to(Int64), keys, self.nan_bits)
                    for stripe in cutlass.range_constexpr(self.tile_stripes):
                        column = (tile.to(Int64) * self.tile_stripes + stripe) * 256 + thread
                        valid = column < scores.shape[1]
                        key = keys[stripe]
                        digit = (
                            (key >> 8)
                            if cutlass.const_expr(digit_pass == 0)
                            else (key & Uint32(255))
                        ).to(Int32)
                        if cutlass.const_expr(digit_pass == 0):
                            active = cute.arch.vote_ballot_sync(valid).to(Uint32)
                            matches = cute.arch.match_sync(Uint32(0xFFFFFFFF), digit) & active
                            if valid & ((matches & lower_lanes) == 0):
                                cute.arch.atomic_add(
                                    _elem_pointer(histogram, (digit, warp)),
                                    cute.arch.popc(matches).to(Int32),
                                )
                        else:
                            if valid & ((key >> 8).to(Int32) == high_digit):
                                cute.arch.atomic_add(
                                    _elem_pointer(histogram, (digit, warp)), Int32(1)
                                )
                cute.arch.sync_threads()
                digit = 255 - thread
                population = Int32(0)
                for other_warp in cutlass.range_constexpr(8):
                    population += histogram[digit, other_warp]
                inclusive = _inclusive_block_sum(population, warp_totals)
                preceding = inclusive - population
                rank = Int32(self.width)
                if cutlass.const_expr(digit_pass == 1):
                    rank -= threshold_data[1]
                if (preceding < rank) & (inclusive >= rank):
                    if cutlass.const_expr(digit_pass == 0):
                        threshold_data[0] = digit
                        threshold_data[1] = preceding
                    else:
                        threshold_data[2] = digit
                        threshold_data[3] = preceding
                cute.arch.sync_threads()

            threshold = ((threshold_data[0] << 8) | threshold_data[2]).to(Uint32)
            greater_count = threshold_data[1] + threshold_data[3]
            ties_needed = self.width - greater_count
            greater_before = Int32(0)
            equal_before = Int32(0)

            for tile in cutlass.range(tiles):
                _load_key_tile(scores, row, tile.to(Int64), keys, self.nan_bits)
                for stripe in cutlass.range_constexpr(self.tile_stripes):
                    column = (tile.to(Int64) * self.tile_stripes + stripe) * 256 + thread
                    valid = column < scores.shape[1]
                    key = keys[stripe]
                    greater = cute.arch.vote_ballot_sync(valid & (key > threshold))
                    equal = cute.arch.vote_ballot_sync(valid & (key == threshold))
                    if lane == 0:
                        greater_prefixes[stripe * 8 + warp] = cute.arch.popc(greater).to(Int32)
                        equal_prefixes[stripe * 8 + warp] = cute.arch.popc(equal).to(Int32)
                cute.arch.sync_threads()
                greater_population = Int32(0)
                equal_population = Int32(0)
                if thread < self.tile_stripes * 8:
                    greater_population = greater_prefixes[thread]
                    equal_population = equal_prefixes[thread]
                greater_inclusive = _inclusive_block_sum(greater_population, warp_totals)
                equal_inclusive = _inclusive_block_sum(equal_population, warp_totals)
                if thread < self.tile_stripes * 8:
                    greater_prefixes[thread] = greater_inclusive - greater_population
                    equal_prefixes[thread] = equal_inclusive - equal_population
                if thread == 255:
                    threshold_data[0] = greater_inclusive
                    threshold_data[1] = equal_inclusive
                cute.arch.sync_threads()
                for stripe in cutlass.range_constexpr(self.tile_stripes):
                    column = (tile.to(Int64) * self.tile_stripes + stripe) * 256 + thread
                    valid = column < scores.shape[1]
                    key = keys[stripe]
                    greater = cute.arch.vote_ballot_sync(valid & (key > threshold)).to(Uint32)
                    equal = cute.arch.vote_ballot_sync(valid & (key == threshold)).to(Uint32)
                    if valid & (key > threshold):
                        slot = (
                            greater_before
                            + greater_prefixes[stripe * 8 + warp]
                            + cute.arch.popc(greater & lower_lanes).to(Int32)
                        )
                        selected[row, slot] = (
                            column.to(Int32)
                            if key > Uint32(self.negative_infinity_key)
                            else Int32(-1)
                        )
                    if valid & (key == threshold):
                        tie_rank = (
                            equal_before
                            + equal_prefixes[stripe * 8 + warp]
                            + cute.arch.popc(equal & lower_lanes).to(Int32)
                        )
                        if tie_rank < ties_needed:
                            selected[row, greater_count + tie_rank] = (
                                column.to(Int32)
                                if key > Uint32(self.negative_infinity_key)
                                else Int32(-1)
                            )
                greater_before += threshold_data[0]
                equal_before += threshold_data[1]
                cute.arch.sync_threads()


def _score_rows(scores: Tensor) -> Tensor | None:
    """View ``(..., G)`` scores as ``(rows, G)`` with unit column stride, or None."""
    columns = scores.shape[-1]
    if scores.is_contiguous():
        return scores.view(-1, columns)
    if scores.stride(-1) != 1:
        return None
    row_stride = scores.stride(-2)
    if row_stride < columns and scores.shape[-2] > 1:
        return None
    for dim in range(scores.ndim - 2):
        if (
            scores.shape[dim] > 1
            and scores.stride(dim) != scores.stride(dim + 1) * scores.shape[dim + 1]
        ):
            return None
    rows = scores.numel() // columns if columns else 0
    return scores.as_strided((rows, columns), (max(row_stride, columns), 1))


def _infinity_bits(dtype: torch.dtype) -> int:
    return 0x7C00 if dtype == torch.float16 else 0x7F80


def _compile_warp(dtype: torch.dtype, stripes: int, topk: int, chunk: bool = False) -> Any:
    rows, runtime_columns = cute.sym_int(), cute.sym_int()
    kernel = _WarpRadixSelector(stripes, topk, _infinity_bits(dtype), chunk_output=chunk)
    scores = _make_fake_tensor(Uint16, (rows, runtime_columns), 1)
    ids = _make_fake_tensor(Int32, (rows, topk), 1)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    if chunk:
        bits = _make_fake_tensor(Uint16, (rows, topk), 1)
        return cute.compile(
            kernel.select_chunk,
            scores,
            ids,
            bits,
            Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )
    return cute.compile(kernel, scores, ids, stream, options="--enable-tvm-ffi")


def _get_warp_kernel(
    dtype: torch.dtype,
    stripes: int,
    topk: int,
    device: torch.device,
    chunk: bool = False,
) -> Any:
    target = torch.cuda.get_device_capability(device)
    key = (target, dtype, stripes, topk, "chunk") if chunk else (target, dtype, stripes, topk)
    fn = _WARP_CACHE.get(key)
    if fn is None:
        fn = _compile_warp(dtype, stripes, topk, chunk=chunk)
        _WARP_CACHE[key] = fn
    return fn


def _select_rows(flat: Tensor, topk: int, output: Tensor) -> None:
    kernel = _get_warp_kernel(flat.dtype, (flat.shape[1] + 255) // 256, topk, flat.device)
    kernel(flat.view(torch.uint16), output)


def _select_chunk(
    part: Tensor,
    topk: int,
    first_column: int,
    ids: Tensor,
    bits: Tensor,
) -> None:
    kernel = _get_warp_kernel(
        part.dtype, (part.shape[1] + 255) // 256, topk, part.device, chunk=True
    )
    kernel(part.view(torch.uint16), ids, bits, first_column)


def _select_wide_rows(flat: Tensor, topk: int) -> Tensor:
    """Exact top-``topk`` for ``4096 < G <= 65536`` via column chunks + candidate select."""
    rows, columns = flat.shape
    max_direct = FAST_STRIPES * 256
    chunk_count = (columns + max_direct - 1) // max_direct
    per_chunk = (columns + chunk_count - 1) // chunk_count
    chunk_columns = ((per_chunk + 255) // 256) * 256
    chunk_count = (columns + chunk_columns - 1) // chunk_columns
    ids = torch.empty((rows, chunk_count, topk), device=flat.device, dtype=torch.int32)
    bits = torch.empty((rows, chunk_count, topk), device=flat.device, dtype=torch.uint16)
    for chunk in range(chunk_count):
        start = chunk * chunk_columns
        _select_chunk(
            flat[:, start : start + chunk_columns],
            topk,
            start,
            ids[:, chunk],
            bits[:, chunk],
        )
    last_columns = columns - (chunk_count - 1) * chunk_columns
    if last_columns < topk:
        negative_infinity = (_infinity_bits(flat.dtype) | 0x8000) - 0x10000
        bits[:, -1, last_columns:].view(torch.int16).fill_(negative_infinity)
    positions = torch.empty((rows, topk), device=flat.device, dtype=torch.int32)
    _select_rows(bits.view(rows, chunk_count * topk).view(flat.dtype), topk, positions)
    return torch.where(
        positions >= 0,
        ids.view(rows, chunk_count * topk).gather(1, positions.clamp(min=0).long()),
        -1,
    )


def _select_long_blocks(scores: Tensor, topk: int) -> Tensor:
    """Exact top-``topk`` for ``G > 65536`` via bounded-storage streaming CTA radix."""
    columns = scores.shape[-1]
    if not 1 <= columns < 2**31:
        raise ValueError("the final score dimension must be positive and fit int32")
    flat = scores.contiguous().view(-1, columns)
    output = torch.empty((flat.shape[0], topk), device=scores.device, dtype=torch.int32)
    if flat.shape[0] == 0:
        return output.view(*scores.shape[:-1], topk)
    capability = torch.cuda.get_device_capability(scores.device)
    target = os.environ.get("CUTE_DSL_ARCH", f"sm_{capability[0]}{capability[1]}")
    key = (target, scores.dtype, "streaming", topk)
    fn = _LONG_CACHE.get(key)
    if fn is None:
        rows, runtime_columns = cute.sym_int(), cute.sym_int()
        fn = cute.compile(
            _StreamingRadixSelector(topk, scores.dtype == torch.float16),
            _make_fake_tensor(
                Float16 if scores.dtype == torch.float16 else BFloat16,
                (rows, runtime_columns),
                1,
            ),
            _make_fake_tensor(Int32, (rows, topk), 1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _LONG_CACHE[key] = fn
    fn(flat, output)
    return output.view(*scores.shape[:-1], topk)


@torch.no_grad()
def select_blocks_cute(scores: Tensor, topk: int) -> Tensor:
    """Select exact unordered int32 top-K column IDs from CUDA FP16/BF16 ``(..., G)`` scores.

    Args:
        scores: Row-contiguous (unit column stride, uniformly strided rows) CUDA
            ``float16`` or ``bfloat16`` score tensor of shape ``(..., G)``.
        topk: Number of blocks to select per row, in ``[1, min(G, 128)]``.

    Returns:
        ``(..., topk)`` ``int32`` unordered column IDs with exact IEEE 16-bit
        ordering (``NaN > +inf > finite > +0 > -0 > -inf``), lower-ID tie
        breaking, and ``-1`` for selected ``-inf`` entries.
    """
    if not scores.is_cuda or scores.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("select_blocks_cute requires a CUDA FP16 or BF16 score tensor")
    if not cute_selector_available(scores.device):
        raise RuntimeError(
            "select_blocks_cute requires cutlass.cute + tvm_ffi on SM80, SM90, SM103, or SM120"
        )
    if scores.ndim < 1 or scores.shape[-1] < 1:
        raise ValueError("the final score dimension must be positive")
    if (
        not isinstance(topk, int)
        or isinstance(topk, bool)
        or not 1 <= topk <= min(scores.shape[-1], 128)
    ):
        raise ValueError("topk must be in [1, min(G, 128)]")

    flat = _score_rows(scores)
    if flat is None:
        raise ValueError(
            "scores must be row-contiguous: unit column stride and uniformly strided rows"
        )
    if flat.shape[0] == 0:
        return torch.empty((*scores.shape[:-1], topk), device=scores.device, dtype=torch.int32)

    columns = scores.shape[-1]
    if columns > MAX_COLUMNS:
        return _select_long_blocks(scores, topk)
    if columns > FAST_STRIPES * 256:
        return _select_wide_rows(flat, topk).view(*scores.shape[:-1], topk)
    output = torch.empty((flat.shape[0], topk), device=scores.device, dtype=torch.int32)
    _select_rows(flat, topk, output)
    return output.view(*scores.shape[:-1], topk)
