# Copyright (c) ModelScope Contributors. All rights reserved.
"""Vendored UV-Net (Autodesk AI Lab) network definition for B-Rep encoding.

Importing this package pulls in ``dgl``; it is therefore imported lazily by the B-Rep
encoder factory and never during a plain ``import swift``.
"""
from .encoders import (UVNetCurveEncoder, UVNetGraphEncoder, UVNetSurfaceEncoder)
from .models import FACE_FEATURE_DIM, UVNetBrepBackbone

__all__ = [
    'UVNetCurveEncoder',
    'UVNetSurfaceEncoder',
    'UVNetGraphEncoder',
    'UVNetBrepBackbone',
    'FACE_FEATURE_DIM',
]
