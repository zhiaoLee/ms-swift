# Copyright (c) ModelScope Contributors. All rights reserved.
"""Bridge modules connecting a pretrained UV-Net to Qwen3-VL.

Pipeline per B-Rep ``.bin`` graph:

    DGL face-adjacency graph
      -> UV-Net backbone           (per-face geometric features, [N_faces, enc_dim])
      -> BrepTokenResampler        (fixed `num_tokens` learned-query attention pooling)
      -> BrepProjector             (MLP into the LLM hidden size)
      -> replaces <|brep_pad|> embeddings inside Qwen3-VL.

By default the UV-Net backbone is the *vendored* ``UVNetBrepBackbone`` (see
``swift/model/models/uvnet/``), so no external UV-Net repository is needed at deploy
time. ``encoder_class`` can still point at any ``package.module:ClassName`` returning a
``[total_faces, encoder_output_dim]`` tensor, for users who keep their own backbone.
"""
import importlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch
from torch import nn

# Default vendored UV-Net backbone and its per-face feature dim (node_emb 64 + graph 128).
VENDORED_BACKBONE = 'swift.model.models.uvnet:UVNetBrepBackbone'
DEFAULT_ENCODER_OUTPUT_DIM = 192


def import_object(path: str):
    """Import ``package.module:object`` (``package.module.object`` also works)."""
    module_name, sep, object_name = path.partition(':')
    if not sep:
        module_name, _, object_name = path.rpartition('.')
    if not module_name or not object_name:
        raise ValueError(f'Invalid import path: {path!r}. Expected package.module:ClassName.')
    return getattr(importlib.import_module(module_name), object_name)


def _unwrap_state_dict(checkpoint: Any, state_dict_key: Optional[str] = None) -> Dict[str, torch.Tensor]:
    if state_dict_key:
        for key in state_dict_key.split('.'):
            checkpoint = checkpoint[key]
    elif isinstance(checkpoint, dict):
        for key in ('state_dict', 'model_state_dict', 'model'):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError('UV-Net checkpoint must contain a state_dict-like mapping.')
    return checkpoint


def load_module_checkpoint(module: nn.Module,
                           checkpoint_path: str,
                           *,
                           state_dict_key: Optional[str] = None,
                           strip_prefix: str = '',
                           strict: bool = False):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'UV-Net checkpoint not found: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = _unwrap_state_dict(checkpoint, state_dict_key)
    if strip_prefix:
        state_dict = {
            key[len(strip_prefix):] if key.startswith(strip_prefix) else key: value
            for key, value in state_dict.items()
        }
    return module.load_state_dict(state_dict, strict=strict)


@dataclass
class BrepEncoderConfig:
    # Backbone. Defaults target the vendored UV-Net so no env vars are required.
    encoder_class: str = VENDORED_BACKBONE
    encoder_kwargs: Dict[str, Any] = field(default_factory=dict)
    encoder_output_dim: int = DEFAULT_ENCODER_OUTPUT_DIM
    # Bridge.
    num_tokens: int = 64
    resampler_heads: int = 8
    projector_hidden_dim: int = 1024
    # How to call the backbone and pick its output.
    forward_mode: str = 'graph'
    output_key: Optional[str] = None
    output_index: int = 0
    node_type: Optional[str] = None
    node_feature_key: str = 'x'
    edge_feature_key: str = 'x'
    # Pretrained UV-Net checkpoint key handling. Defaults match the PyTorch-Lightning
    # MFCAD checkpoint (keys live under ``state_dict`` and carry a ``model.`` prefix).
    checkpoint_state_dict_key: Optional[str] = 'state_dict'
    checkpoint_strip_prefix: str = 'model.'
    # Keep pretrained BatchNorm running stats frozen even when Trainer calls model.train().
    freeze_batchnorm: bool = True

    @classmethod
    def from_env(cls) -> 'BrepEncoderConfig':
        kwargs: Dict[str, Any] = {}
        if os.environ.get('BREP_ENCODER_CLASS'):
            kwargs['encoder_class'] = os.environ['BREP_ENCODER_CLASS']
        if os.environ.get('BREP_ENCODER_KWARGS'):
            kwargs['encoder_kwargs'] = json.loads(os.environ['BREP_ENCODER_KWARGS'])
        if os.environ.get('BREP_ENCODER_OUTPUT_DIM'):
            kwargs['encoder_output_dim'] = int(os.environ['BREP_ENCODER_OUTPUT_DIM'])
        if os.environ.get('BREP_NUM_TOKENS'):
            kwargs['num_tokens'] = int(os.environ['BREP_NUM_TOKENS'])
        if os.environ.get('BREP_RESAMPLER_HEADS'):
            kwargs['resampler_heads'] = int(os.environ['BREP_RESAMPLER_HEADS'])
        if os.environ.get('BREP_PROJECTOR_HIDDEN_DIM'):
            kwargs['projector_hidden_dim'] = int(os.environ['BREP_PROJECTOR_HIDDEN_DIM'])
        if os.environ.get('BREP_FORWARD_MODE'):
            kwargs['forward_mode'] = os.environ['BREP_FORWARD_MODE']
        if os.environ.get('BREP_OUTPUT_KEY'):
            kwargs['output_key'] = os.environ['BREP_OUTPUT_KEY']
        if os.environ.get('BREP_OUTPUT_INDEX'):
            kwargs['output_index'] = int(os.environ['BREP_OUTPUT_INDEX'])
        if os.environ.get('BREP_NODE_TYPE'):
            kwargs['node_type'] = os.environ['BREP_NODE_TYPE']
        if os.environ.get('BREP_NODE_FEATURE_KEY'):
            kwargs['node_feature_key'] = os.environ['BREP_NODE_FEATURE_KEY']
        if os.environ.get('BREP_EDGE_FEATURE_KEY'):
            kwargs['edge_feature_key'] = os.environ['BREP_EDGE_FEATURE_KEY']
        if os.environ.get('BREP_CKPT_STATE_DICT_KEY') is not None:
            kwargs['checkpoint_state_dict_key'] = os.environ['BREP_CKPT_STATE_DICT_KEY'] or None
        if os.environ.get('BREP_CKPT_STRIP_PREFIX') is not None:
            kwargs['checkpoint_strip_prefix'] = os.environ['BREP_CKPT_STRIP_PREFIX']
        if os.environ.get('BREP_FREEZE_BATCHNORM'):
            kwargs['freeze_batchnorm'] = os.environ['BREP_FREEZE_BATCHNORM'].lower() in ('1', 'true', 'yes')
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str) -> 'BrepEncoderConfig':
        with open(path, encoding='utf-8') as f:
            return cls(**json.load(f))

    def save(self, path: str) -> None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)


class ExternalUVNetEncoder(nn.Module):
    """Normalize a UV-Net backbone to a ``[total_faces, encoder_output_dim]`` tensor."""

    def __init__(self, config: BrepEncoderConfig):
        super().__init__()
        encoder_cls = import_object(config.encoder_class)
        self.encoder = encoder_cls(**config.encoder_kwargs)
        self.config = config
        self._bn_locked = False

    def lock_batchnorm(self):
        """Keep pretrained BatchNorm running stats frozen across Trainer.train() calls."""
        self._bn_locked = True
        self.eval()
        return self

    def train(self, mode: bool = True):
        if self._bn_locked:
            return super().train(False)
        return super().train(mode)

    def _select_output(self, output):
        if self.config.output_key:
            output = output[self.config.output_key] if isinstance(output, dict) else getattr(
                output, self.config.output_key)
        elif isinstance(output, (tuple, list)):
            output = output[self.config.output_index]
        if not isinstance(output, torch.Tensor) or output.ndim != 2:
            raise TypeError('UV-Net must return a [total_faces, hidden_size] tensor; '
                            'configure BREP_OUTPUT_KEY/INDEX or wrap the backbone accordingly.')
        if output.shape[-1] != self.config.encoder_output_dim:
            raise ValueError(f'UV-Net output dim is {output.shape[-1]}, expected '
                             f'{self.config.encoder_output_dim}.')
        return output

    def forward(self, graph):
        if self.config.forward_mode == 'graph':
            output = self.encoder(graph)
        elif self.config.forward_mode == 'graph_data':
            if self.config.node_type:
                node_features = graph.nodes[self.config.node_type].data[self.config.node_feature_key]
            else:
                node_features = graph.ndata[self.config.node_feature_key]
            edge_features = graph.edata[self.config.edge_feature_key]
            output = self.encoder(node_features, edge_features, graph)
        else:
            raise ValueError(f'Unsupported forward_mode: {self.config.forward_mode}')
        return self._select_output(output)


def get_graph_batch_num_nodes(graph, node_type: Optional[str] = None) -> List[int]:
    counts = graph.batch_num_nodes(node_type) if node_type else graph.batch_num_nodes()
    if isinstance(counts, dict):
        if node_type is None:
            raise ValueError('node_type must be set for a heterogeneous DGL graph.')
        counts = counts[node_type]
    return [int(value) for value in counts.cpu().tolist()]


class BrepTokenResampler(nn.Module):
    """Permutation-invariant learned-query pooling to a fixed token count."""

    def __init__(self, hidden_size: int, num_tokens: int = 64, num_heads: int = 8):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError(f'hidden_size={hidden_size} must be divisible by num_heads={num_heads}.')
        self.queries = nn.Parameter(torch.empty(num_tokens, hidden_size))
        self.input_norm = nn.LayerNorm(hidden_size)
        self.query_norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.output_norm = nn.LayerNorm(hidden_size)
        nn.init.normal_(self.queries, std=hidden_size**-0.5)

    @property
    def num_tokens(self) -> int:
        return self.queries.shape[0]

    def forward(self, face_features: torch.Tensor, face_counts: List[int]) -> torch.Tensor:
        if sum(face_counts) != face_features.shape[0]:
            raise ValueError(f'face_counts sum to {sum(face_counts)}, but UV-Net returned '
                             f'{face_features.shape[0]} rows.')
        chunks = face_features.split(face_counts, dim=0)
        outputs = []
        for chunk in chunks:
            if chunk.shape[0] == 0:
                raise ValueError('A B-Rep graph contains no face nodes.')
            query = self.query_norm(self.queries).unsqueeze(0)
            values = self.input_norm(chunk).unsqueeze(0)
            pooled, _ = self.attention(query, values, values, need_weights=False)
            outputs.append(self.output_norm(pooled.squeeze(0)))
        return torch.cat(outputs, dim=0)


class BrepProjector(nn.Module):
    """Two-layer MLP from the UV-Net feature space into the LLM hidden space."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features)
