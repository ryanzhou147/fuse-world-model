"""Batched grid shifts."""

import numpy as np

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def shift(x: np.ndarray, dr: int, dc: int, fill=0) -> np.ndarray:
    """Move every value of the last two axes by (dr, dc); out[r, c] = x[r - dr, c - dc]."""
    out = np.full_like(x, fill)
    h, w = x.shape[-2:]
    rs_out, rs_in = (
        (slice(dr, h), slice(0, h - dr)) if dr >= 0 else (slice(0, h + dr), slice(-dr, h))
    )
    cs_out, cs_in = (
        (slice(dc, w), slice(0, w - dc)) if dc >= 0 else (slice(0, w + dc), slice(-dc, w))
    )
    out[..., rs_out, cs_out] = x[..., rs_in, cs_in]
    return out
