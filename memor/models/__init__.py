# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Memor neural network modules."""

from memor.config import (
    GroundingConfig,
    MemorConfig,
    NavigationConfig,
    SparseRoutingPolicy,
    TrackHeadConfig,
)

from .consolidator import PackedKVExporter, SparseAAT
from .decoders import (
    DEFAULT_TRACK_HEAD_CONFIG_FILENAME,
    DEFAULT_TRACK_HEAD_FILENAME,
    CameraHead,
    ConvStack,
    MoGeV2ConvHead,
    PointmapDecoder,
    PoseDecoder,
    Resampler,
    ResidualConvBlock,
    ScaleDecoder,
    TrackDecoder,
    VCTKVExporter,
    invert_radial_log_displacement,
    normalized_view_plane_uv,
)
from .encoder import DINOv3Encoder
from .folding import (
    InferenceWeightReport,
    cast_inference_weights,
    cast_navigation_decoder_weights,
    fold_encoder_layer_scales,
    fold_grounding_head,
    fold_model_weights,
    fold_navigation_decoder_weights,
    fold_track_decoder,
    fold_vct_decoder_layer_scales,
)
from .grounding import (
    DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME,
    DEFAULT_GROUNDING_HEAD_FILENAME,
    GroundingHead,
    GroundingLayerKVExporter,
)
from .grounding_text import (
    GROUNDING_VOCAB_METADATA_KEY,
    BertWordPieceTokenizer,
    JinaBertTextEncoder,
)
from .memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_CONFIG_FILENAME,
    DEFAULT_HUB_REPO_ID,
    Memor,
    resolve_pretrained_checkpoint,
)
from .navigation import (
    DEFAULT_MEMOR_FLOOR,
    DEFAULT_NAVIGATION_CHECKPOINT_FILENAME,
    DEFAULT_NAVIGATION_CONFIG_FILENAME,
    DEFAULT_SOURCE_FLOOR_M,
    FLOW_TIME_EMBEDDING_SCALE,
    GoalEncoder,
    NavigationDecoder,
    NavigationHead,
    NavigationPoseMLPHead,
    ScalePriorHead,
    align_history_poses,
    compute_history_velocity,
    medoid_trajectory_index,
    nominal_capture_times,
    sinusoidal_scalar_embedding,
)

__all__ = [
    "DEFAULT_CHECKPOINT_FILENAME",
    "DEFAULT_CONFIG_FILENAME",
    "DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME",
    "DEFAULT_GROUNDING_HEAD_FILENAME",
    "DEFAULT_HUB_REPO_ID",
    "DEFAULT_MEMOR_FLOOR",
    "DEFAULT_NAVIGATION_CHECKPOINT_FILENAME",
    "DEFAULT_NAVIGATION_CONFIG_FILENAME",
    "DEFAULT_SOURCE_FLOOR_M",
    "DEFAULT_TRACK_HEAD_CONFIG_FILENAME",
    "DEFAULT_TRACK_HEAD_FILENAME",
    "FLOW_TIME_EMBEDDING_SCALE",
    "GROUNDING_VOCAB_METADATA_KEY",
    "BertWordPieceTokenizer",
    "CameraHead",
    "ConvStack",
    "DINOv3Encoder",
    "GoalEncoder",
    "GroundingConfig",
    "GroundingHead",
    "GroundingLayerKVExporter",
    "InferenceWeightReport",
    "JinaBertTextEncoder",
    "Memor",
    "MemorConfig",
    "MoGeV2ConvHead",
    "NavigationConfig",
    "NavigationDecoder",
    "NavigationHead",
    "NavigationPoseMLPHead",
    "PackedKVExporter",
    "PointmapDecoder",
    "PoseDecoder",
    "Resampler",
    "ResidualConvBlock",
    "ScaleDecoder",
    "ScalePriorHead",
    "SparseAAT",
    "SparseRoutingPolicy",
    "TrackDecoder",
    "TrackHeadConfig",
    "VCTKVExporter",
    "align_history_poses",
    "cast_inference_weights",
    "cast_navigation_decoder_weights",
    "compute_history_velocity",
    "fold_encoder_layer_scales",
    "fold_grounding_head",
    "fold_model_weights",
    "fold_navigation_decoder_weights",
    "fold_track_decoder",
    "fold_vct_decoder_layer_scales",
    "invert_radial_log_displacement",
    "medoid_trajectory_index",
    "nominal_capture_times",
    "normalized_view_plane_uv",
    "resolve_pretrained_checkpoint",
    "sinusoidal_scalar_embedding",
]
