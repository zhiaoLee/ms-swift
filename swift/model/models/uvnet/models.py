# Copyright (c) ModelScope Contributors. All rights reserved.
"""Vendored UV-Net backbone exposing per-face geometric features.

The upstream ``uvnet.models.UVNetSegmenter`` returns 16-d MFCAD segmentation logits.
For B-Rep -> LLM bridging we want the *richer* pre-classification representation, so
``UVNetBrepBackbone`` reuses the exact curve/surface/graph encoders (whose submodule
names match the MFCAD checkpoint) but its ``forward`` returns the per-face
``local_global_feat`` = concat(node_emb[64], graph_emb[128]) = 192-d, dropping the
segmentation head.

Input contract (one batched homogeneous DGL ``face-adjacency`` graph):
  * ``graph.ndata['x']``: face UV-grids, shape ``[N_faces, 10, 10, 7]`` (3 point + 3
    normal + 1 trimming-mask channels), any float dtype.
  * ``graph.edata['x']``: edge UV-grids, shape ``[N_edges, 10, 6]`` (3 point + 3
    tangent channels).
The channels-last -> channels-first permutation that the upstream training loop does
outside the model is performed here, guarded so an already-permuted graph is left
untouched.
"""
import torch
from torch import nn

from .encoders import UVNetCurveEncoder, UVNetGraphEncoder, UVNetSurfaceEncoder

# MFCAD checkpoint geometry (output/072015): num_classes=16, crv_in_channels=6.
SURF_IN_CHANNELS = 7
SURF_EMB_DIM = 64
CRV_EMB_DIM = 64
GRAPH_EMB_DIM = 128
# Per-face feature dim returned by forward(): node_emb (srf branch) + graph readout.
FACE_FEATURE_DIM = SURF_EMB_DIM + GRAPH_EMB_DIM  # 192


class UVNetBrepBackbone(nn.Module):
    """UV-Net encoders that emit a ``[total_faces, 192]`` per-face feature tensor."""

    def __init__(self,
                 crv_in_channels: int = 6,
                 crv_emb_dim: int = CRV_EMB_DIM,
                 srf_emb_dim: int = SURF_EMB_DIM,
                 graph_emb_dim: int = GRAPH_EMB_DIM):
        super().__init__()
        self.curv_encoder = UVNetCurveEncoder(in_channels=crv_in_channels, output_dims=crv_emb_dim)
        self.surf_encoder = UVNetSurfaceEncoder(in_channels=SURF_IN_CHANNELS, output_dims=srf_emb_dim)
        self.graph_encoder = UVNetGraphEncoder(srf_emb_dim, crv_emb_dim, graph_emb_dim)
        self.output_dim = srf_emb_dim + graph_emb_dim

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    @staticmethod
    def _to_channels_first(x: torch.Tensor, in_channels: int) -> torch.Tensor:
        """Permute UV-grids to channels-first if they are stored channels-last."""
        if x.dim() == 4:  # face grid [N, u, v, C] -> [N, C, u, v]
            if x.shape[1] != in_channels and x.shape[-1] == in_channels:
                x = x.permute(0, 3, 1, 2).contiguous()
        elif x.dim() == 3:  # edge grid [N, u, C] -> [N, C, u]
            if x.shape[1] != in_channels and x.shape[-1] == in_channels:
                x = x.permute(0, 2, 1).contiguous()
        return x

    def forward(self, batched_graph) -> torch.Tensor:
        param_dtype = self.dtype
        face_feat = batched_graph.ndata['x'].to(dtype=param_dtype)
        edge_feat = batched_graph.edata['x'].to(dtype=param_dtype)
        face_feat = self._to_channels_first(face_feat, self.surf_encoder.in_channels)
        edge_feat = self._to_channels_first(edge_feat, self.curv_encoder.in_channels)

        hidden_crv = self.curv_encoder(edge_feat)
        hidden_srf = self.surf_encoder(face_feat)
        node_emb, graph_emb = self.graph_encoder(batched_graph, hidden_srf, hidden_crv)

        num_nodes_per_graph = batched_graph.batch_num_nodes().to(node_emb.device)
        graph_emb = graph_emb.repeat_interleave(num_nodes_per_graph, dim=0)
        return torch.cat((node_emb, graph_emb), dim=1)  # [total_faces, 192]
