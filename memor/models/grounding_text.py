# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone pure-PyTorch Jina-CLIP-v1 ALiBi BERT text encoder and WordPiece tokenizer.

Implements the exact ``jinaai/jina-bert-flash-implementation`` text tower used by
Memor's referring language grounding head (post-norm ALiBi self-attention + GEGLU
MLP, zero ``transformers``/``flash_attn``/``trust_remote_code`` dependencies) and
a pure-Python uncased BERT WordPiece tokenizer compatible with ``jinaai/jina-clip-v1``.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memor.config import GroundingConfig
from memor.models.blocks import apply_linear

DEFAULT_JINA_TEXT_REPO_ID = "jinaai/jina-clip-v1"
DEFAULT_JINA_TEXT_REVISION = "ceb3e44ca4d6eceaa4f3fb58b1c1a5748b3f29b6"
GROUNDING_VOCAB_METADATA_KEY = "memor.grounding_vocab"


# ---------------------------------------------------------------------------
# Pure-Python uncased BERT WordPiece tokenizer (exact match to BertTokenizer)
# ---------------------------------------------------------------------------


def _is_whitespace(char: str) -> bool:
    if char in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(char) == "Zs"


def _is_control(char: str) -> bool:
    if char in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(char).startswith("C")


def _is_punctuation(char: str) -> bool:
    cp = ord(char)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(char).startswith("P")


def _is_chinese_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _clean_text(text: str) -> str:
    output: list[str] = []
    for char in text:
        cp = ord(char)
        if cp == 0 or cp == 0xFFFD or _is_control(char):
            continue
        if _is_whitespace(char):
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


def _tokenize_chinese_chars(text: str) -> str:
    output: list[str] = []
    for char in text:
        if _is_chinese_char(ord(char)):
            output.append(" ")
            output.append(char)
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


def _strip_accents(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def _split_on_punctuation(token: str) -> list[str]:
    if not token:
        return []
    output: list[list[str]] = []
    start_new = True
    for char in token:
        if _is_punctuation(char):
            output.append([char])
            start_new = True
        else:
            if start_new:
                output.append([])
            start_new = False
            output[-1].append(char)
    return ["".join(chars) for chars in output]


class BertWordPieceTokenizer:
    """Standalone uncased BERT WordPiece tokenizer matching ``jinaai/jina-clip-v1``."""

    def __init__(
        self,
        vocab: dict[str, int],
        *,
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        cls_token: str = "[CLS]",
        sep_token: str = "[SEP]",
        max_input_chars_per_word: int = 100,
    ) -> None:
        self.vocab = vocab
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.cls_token = cls_token
        self.sep_token = sep_token
        self.pad_token_id = int(vocab[pad_token])
        self.unk_token_id = int(vocab[unk_token])
        self.cls_token_id = int(vocab[cls_token])
        self.sep_token_id = int(vocab[sep_token])
        self.special_tokens = frozenset(
            tok for tok in (pad_token, unk_token, cls_token, sep_token, "[MASK]") if tok in vocab
        )
        self.max_input_chars_per_word = int(max_input_chars_per_word)

    @classmethod
    def from_vocab_lines(cls, lines: Iterable[str]) -> BertWordPieceTokenizer:
        """Build a tokenizer from an ordered iterable of ``vocab.txt`` token strings."""
        vocab: dict[str, int] = {}
        for idx, line in enumerate(lines):
            token = line.rstrip("\r\n")
            vocab[token] = idx
        if not vocab:
            raise ValueError("Vocabulary must not be empty.")
        return cls(vocab)

    @classmethod
    def from_vocab_text(cls, text: str) -> BertWordPieceTokenizer:
        """Build a tokenizer from the raw UTF-8 contents of a BERT ``vocab.txt``."""
        return cls.from_vocab_lines(text.splitlines())

    @classmethod
    def from_vocab_file(cls, path: str | Path) -> BertWordPieceTokenizer:
        """Load a tokenizer from a local ``vocab.txt`` file."""
        return cls.from_vocab_text(Path(path).expanduser().read_text(encoding="utf-8"))

    def _wordpiece_tokenize(self, token: str) -> list[str]:
        if len(token) > self.max_input_chars_per_word:
            return [self.unk_token]
        sub_tokens: list[str] = []
        start = 0
        length = len(token)
        while start < length:
            end = length
            cur_substr: str | None = None
            while start < end:
                substr = token[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self.vocab:
                    cur_substr = substr
                    break
                end -= 1
            if cur_substr is None:
                return [self.unk_token]
            sub_tokens.append(cur_substr)
            start = end
        return sub_tokens

    def tokenize(self, text: str) -> list[str]:
        """Tokenize ``text`` into uncased WordPiece tokens (without ``[CLS]``/``[SEP]``)."""
        cleaned = _tokenize_chinese_chars(_clean_text(text))
        tokens: list[str] = []
        for raw_token in cleaned.strip().split():
            if raw_token in self.special_tokens:
                tokens.append(raw_token)
                continue
            normalized = _strip_accents(raw_token.lower())
            for piece in _split_on_punctuation(normalized):
                if piece in self.special_tokens:
                    tokens.append(piece)
                else:
                    tokens.extend(self._wordpiece_tokenize(piece))
        return tokens

    def encode(self, text: str, *, max_length: int = 512) -> list[int]:
        """Encode one prompt to ``[CLS] ... [SEP]`` token IDs truncated to ``max_length``."""
        if max_length < 2:
            raise ValueError(f"max_length must be >= 2, got {max_length}.")
        pieces = self.tokenize(text)[: max_length - 2]
        ids = [self.cls_token_id]
        ids.extend(self.vocab.get(piece, self.unk_token_id) for piece in pieces)
        ids.append(self.sep_token_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        max_length: int = 512,
    ) -> tuple[Tensor, Tensor, list[int]]:
        """Encode a batch of prompts into padded ``(input_ids, attention_mask, lengths)``."""
        if not texts:
            raise ValueError("Provide at least one prompt to encode.")
        encoded = [self.encode(text, max_length=max_length) for text in texts]
        lengths = [len(seq) for seq in encoded]
        max_len = max(lengths)
        input_ids = torch.full((len(encoded), max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.bool)
        for row, seq in enumerate(encoded):
            seq_len = len(seq)
            input_ids[row, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, :seq_len] = True
        return input_ids, attention_mask, lengths


def resolve_grounding_vocab_text(
    *,
    vocab_text: str | None = None,
    vocab_path: str | Path | None = None,
    checkpoint_dir: Path | None = None,
    local_files_only: bool = False,
) -> str:
    """Locate the ``jinaai/jina-clip-v1`` BERT ``vocab.txt`` content.

    Checks, in order:
    1. Explicit ``vocab_text`` (e.g. embedded in ``.safetensors`` metadata).
    2. Explicit ``vocab_path``.
    3. Sibling ``vocab.txt`` inside ``checkpoint_dir``.
    4. Hugging Face Hub cache / download via ``huggingface_hub.hf_hub_download``.
    """
    if vocab_text is not None:
        return vocab_text
    if vocab_path is not None:
        return Path(vocab_path).expanduser().read_text(encoding="utf-8")
    if checkpoint_dir is not None:
        sibling = checkpoint_dir / "vocab.txt"
        if sibling.is_file():
            return sibling.read_text(encoding="utf-8")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError(
            "Resolving the grounding tokenizer vocab without embedded metadata or a local "
            "vocab.txt requires `huggingface_hub`."
        ) from error
    downloaded = hf_hub_download(
        repo_id=DEFAULT_JINA_TEXT_REPO_ID,
        filename="vocab.txt",
        revision=DEFAULT_JINA_TEXT_REVISION,
        local_files_only=local_files_only,
    )
    return Path(downloaded).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure-PyTorch Jina-BERT (ALiBi + post-norm + GEGLU)
# ---------------------------------------------------------------------------


def get_alibi_slopes(num_heads: int) -> list[float]:
    """Compute exact ALiBi per-head slopes matching ``jina-bert-flash-implementation``."""

    def _slopes_power_of_2(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        return [start * (start**i) for i in range(n)]

    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}.")
    if math.log2(num_heads).is_integer():
        return _slopes_power_of_2(num_heads)
    closest = 2 ** math.floor(math.log2(num_heads))
    return _slopes_power_of_2(closest) + get_alibi_slopes(2 * closest)[0::2][: num_heads - closest]


class JinaBertEmbeddings(nn.Module):
    """Word + token-type embeddings (no learned position embeddings; ALiBi supplies positions)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        embed_dim: int,
        type_vocab_size: int,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.type_vocab_size = int(type_vocab_size)
        if self.type_vocab_size > 0:
            self.token_type_embeddings = nn.Embedding(self.type_vocab_size, embed_dim)
        else:
            self.token_type_embeddings = None

    def forward(self, input_ids: Tensor) -> Tensor:
        embeddings = self.word_embeddings(input_ids)
        if self.token_type_embeddings is not None:
            token_type_ids = torch.zeros_like(input_ids)
            embeddings = embeddings + self.token_type_embeddings(token_type_ids)
        return embeddings


class JinaBertSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with exact ALiBi linear distance biases."""

    def __init__(self, *, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.Wqkv = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.register_buffer(
            "_alibi_slopes",
            torch.tensor(get_alibi_slopes(self.num_heads), dtype=torch.float32),
            persistent=False,
        )

    def _build_alibi_bias(self, seq_len: int, device: torch.device) -> Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        dist = (pos[None, :] - pos[:, None]).abs()  # (S, S)
        return (dist.unsqueeze(0) * self._alibi_slopes.to(device=device).view(-1, 1, 1)).unsqueeze(
            0
        )  # (1, H, S, S)

    def forward(
        self,
        x: Tensor,
        *,
        attention_mask: Tensor | None,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        batch, seq_len, _ = x.shape
        qkv = apply_linear(x, self.Wqkv, compute_dtype)
        q, k, v = qkv.reshape(batch, seq_len, 3, self.num_heads, self.head_dim).unbind(dim=2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            q_f = q.transpose(1, 2).float()  # (B, H, S, D)
            k_f = k.transpose(1, 2).float()
            scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * self.scale
            scores = scores - self._build_alibi_bias(seq_len, x.device)
            if attention_mask is not None:
                # Match jina-bert-flash-implementation padding bias (-10000 on masked keys).
                pad_mask = (~attention_mask.to(device=x.device, dtype=torch.bool))[:, None, None, :]
                scores = scores.masked_fill(pad_mask, -10000.0)
            attn = torch.softmax(scores, dim=-1).to(compute_dtype)
            context = torch.matmul(attn, v.transpose(1, 2).to(compute_dtype))
        context = context.transpose(1, 2).reshape(batch, seq_len, self.embed_dim).contiguous()
        return apply_linear(context, self.out_proj, compute_dtype)


class JinaBertGLUMLP(nn.Module):
    """Jina-BERT GEGLU FFN: ``wo(gelu(gated) * non_gated)``."""

    def __init__(self, *, embed_dim: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_features = int(intermediate_size)
        self.gated_layers = nn.Linear(embed_dim, 2 * self.hidden_features, bias=False)
        self.wo = nn.Linear(self.hidden_features, embed_dim, bias=True)

    def forward(self, x: Tensor, *, compute_dtype: torch.dtype) -> Tensor:
        proj = apply_linear(x, self.gated_layers, compute_dtype)
        gated, non_gated = proj.chunk(2, dim=-1)
        hidden = F.gelu(gated) * non_gated
        return apply_linear(hidden, self.wo, compute_dtype)


class JinaBertLayer(nn.Module):
    """Post-norm Jina-BERT transformer block (ALiBi MHA + LN + GEGLU MLP + LN)."""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_heads: int,
        intermediate_size: int,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        self.mixer = JinaBertSelfAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.norm1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.mlp = JinaBertGLUMLP(embed_dim=embed_dim, intermediate_size=intermediate_size)
        self.norm2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)

    def forward(
        self,
        x: Tensor,
        *,
        attention_mask: Tensor | None,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        attn_out = self.mixer(x, attention_mask=attention_mask, compute_dtype=compute_dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = F.layer_norm(
                (attn_out.float() + x.float()),
                (self.norm1.weight.numel(),),
                self.norm1.weight.float(),
                self.norm1.bias.float(),
                self.norm1.eps,
            )
            mlp_out = self.mlp(h.to(compute_dtype), compute_dtype=compute_dtype)
            out = F.layer_norm(
                (mlp_out.float() + h),
                (self.norm2.weight.numel(),),
                self.norm2.weight.float(),
                self.norm2.bias.float(),
                self.norm2.eps,
            )
        return out


class JinaBertEncoder(nn.Module):
    """Container holding ``layers`` to mirror ``text_encoder.transformer.encoder.layers``."""

    def __init__(self, config: GroundingConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                JinaBertLayer(
                    embed_dim=config.text_dim,
                    num_heads=config.text_num_heads,
                    intermediate_size=config.text_intermediate_size,
                    layer_norm_eps=config.text_layer_norm_eps,
                )
                for _ in range(config.text_num_layers)
            ]
        )

    def forward(
        self,
        x: Tensor,
        *,
        attention_mask: Tensor | None,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, compute_dtype=compute_dtype)
        return x


class JinaBertTextEncoder(nn.Module):
    """Standalone Jina-CLIP-v1 text encoder returning contextual token embeddings."""

    def __init__(
        self,
        config: GroundingConfig,
        *,
        tokenizer: BertWordPieceTokenizer | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embeddings = JinaBertEmbeddings(
            vocab_size=config.text_vocab_size,
            embed_dim=config.text_dim,
            type_vocab_size=config.text_type_vocab_size,
            padding_idx=0,
        )
        self.emb_ln = nn.LayerNorm(config.text_dim, eps=config.text_layer_norm_eps)
        self.encoder = JinaBertEncoder(config)
        self._tokenizer: BertWordPieceTokenizer | None = tokenizer

    @property
    def tokenizer(self) -> BertWordPieceTokenizer | None:
        return self._tokenizer

    def set_tokenizer(self, tokenizer: BertWordPieceTokenizer) -> None:
        """Attach a :class:`BertWordPieceTokenizer` for string prompt encoding."""
        self._tokenizer = tokenizer

    def ensure_tokenizer(
        self,
        *,
        vocab_text: str | None = None,
        vocab_path: str | Path | None = None,
        checkpoint_dir: Path | None = None,
    ) -> BertWordPieceTokenizer:
        """Ensure a tokenizer is attached, resolving ``vocab.txt`` lazily when needed."""
        if self._tokenizer is None:
            resolved = resolve_grounding_vocab_text(
                vocab_text=vocab_text,
                vocab_path=vocab_path,
                checkpoint_dir=checkpoint_dir,
            )
            self._tokenizer = BertWordPieceTokenizer.from_vocab_text(resolved)
        return self._tokenizer

    def refresh_non_persistent_buffers_(self) -> None:
        """Materialize non-persistent ALiBi slope buffers after ``meta`` device construction."""
        device = self.embeddings.word_embeddings.weight.device
        slopes = torch.tensor(
            get_alibi_slopes(self.config.text_num_heads),
            device=device,
            dtype=torch.float32,
        )
        for layer in self.encoder.layers:
            layer.mixer.register_buffer("_alibi_slopes", slopes.clone(), persistent=False)

    @torch.no_grad()
    def forward_tokens(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        compute_dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Encode ``(B, L)`` token IDs into ``(B, L, text_dim)`` contextual hidden states."""
        device = self.embeddings.word_embeddings.weight.device
        dtype = compute_dtype if compute_dtype is not None else torch.float32
        ids = input_ids.to(device=device, dtype=torch.long)
        mask = (
            None if attention_mask is None else attention_mask.to(device=device, dtype=torch.bool)
        )
        with torch.autocast(device_type=device.type, enabled=False):
            hidden = self.embeddings(ids).float()
            hidden = F.layer_norm(
                hidden,
                (self.emb_ln.weight.numel(),),
                self.emb_ln.weight.float(),
                self.emb_ln.bias.float(),
                self.emb_ln.eps,
            )
        return self.encoder(hidden, attention_mask=mask, compute_dtype=dtype)

    @torch.no_grad()
    def forward(
        self,
        texts: Sequence[str],
        *,
        compute_dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, list[int]]:
        """Tokenize and encode prompts into ``(features [Q, max_L, text_dim], lengths)``."""
        phrases = tuple(str(text).strip() for text in texts)
        if not phrases or any(not phrase for phrase in phrases):
            raise ValueError("Provide at least one nonempty text prompt.")
        tokenizer = self.ensure_tokenizer()
        input_ids, attention_mask, lengths = tokenizer.encode_batch(
            phrases, max_length=self.config.text_max_length
        )
        features = self.forward_tokens(input_ids, attention_mask, compute_dtype=compute_dtype)
        return features, lengths
