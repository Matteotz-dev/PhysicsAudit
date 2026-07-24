"""Tensor diagnostics."""

from __future__ import annotations

import numpy as np


def reduced_2d_trace_free_tensor(reduced: np.ndarray) -> np.ndarray:
    """Map reduced 2D tensor components to a physical symmetric tensor.

    Two-component lab convention: `[Rxx', Rxy]` maps to
    `[[Rxx', Rxy], [Rxy, -Rxx']]`.

    Three-component convention: `[Rxx, Ryy, Rxy]` maps directly to a symmetric
    tensor and may not be trace-free.
    """

    data = np.asarray(reduced)
    if data.shape[-1] == 2:
        rxx = data[..., 0]
        rxy = data[..., 1]
        out = np.empty((*data.shape[:-1], 2, 2), dtype=data.dtype)
        out[..., 0, 0] = rxx
        out[..., 1, 1] = -rxx
        out[..., 0, 1] = rxy
        out[..., 1, 0] = rxy
        return out
    if data.shape[-1] == 3:
        out = np.empty((*data.shape[:-1], 2, 2), dtype=data.dtype)
        out[..., 0, 0] = data[..., 0]
        out[..., 1, 1] = data[..., 1]
        out[..., 0, 1] = data[..., 2]
        out[..., 1, 0] = data[..., 2]
        return out
    raise ValueError("expected reduced 2D tensor with 2 or 3 components")
