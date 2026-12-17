"""Windowing and intensity normalization applied at load time (paper Sec. 3.2).

For a window of width WW and center WC, the bounds are

    L = WC - WW / 2,    H = WC + WW / 2,

HU values are clipped to [L, H] and min-max scaled to [0, 1]:

    X_norm = (CLIP(X, L, H) - L) / (H - L).

Experiment A additionally uses a RAW condition without a window: the minimum
and maximum HU value over the whole TRAINING split of the task are taken, and
the slices of all three splits are scaled with that single pair of constants.
Nothing is clipped, so the few validation and test values outside the training
range map slightly outside [0, 1].
"""

from __future__ import annotations

import numpy as np


def window_bounds(ww: float, wc: float) -> tuple[float, float]:
    """Return the (L, H) bounds of a window."""
    return wc - ww / 2.0, wc + ww / 2.0


def apply_window(hu_images: np.ndarray, ww: float, wc: float) -> np.ndarray:
    """Clip HU values to the window and scale them to [0, 1] (float32).

    Works on a single slice or on a stack of slices; the input is not modified.
    """
    lo, hi = window_bounds(ww, wc)
    out = hu_images.astype(np.float32)
    np.clip(out, lo, hi, out=out)
    out -= lo
    denom = hi - lo
    if denom == 0:
        denom = 1e-8
    out /= denom
    return out


def hu_extrema(hu_images: np.ndarray) -> tuple[int, int]:
    """Return the global (minimum, maximum) HU value of a stack of slices."""
    return int(hu_images.min()), int(hu_images.max())


def raw_minmax_normalize(hu_images: np.ndarray, gmin: float, gmax: float) -> np.ndarray:
    """RAW condition of Experiment A: scale HU values with fixed constants (float32).

    Pass the extrema of the training split (hu_extrema) for the training,
    validation and test splits alike, so that a given HU value is mapped to the
    same input value everywhere. Values outside [gmin, gmax] are not clipped.
    The input is not modified.
    """
    out = hu_images.astype(np.float32)
    denom = gmax - gmin
    if denom == 0:
        denom = 1e-8
    return (out - gmin) / denom
