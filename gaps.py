"""Deterministic four-slot interventions on aligned acoustic features."""
from hashlib import sha256

import numpy as np


def choose_start(observed, key: str, epoch: int | None = None) -> int | None:
    """Return the first slot to hide. None means no intervention.

    During training use the 1-based epoch to choose whether and where to
    intervene. For evaluation omit the epoch to mask every eligible clip.
    """
    valid = np.asarray(observed, dtype=bool)
    if valid.ndim != 1:
        raise ValueError("expected one availability flag per slot")
    if epoch is not None and (not isinstance(epoch, int) or epoch < 1):
        raise ValueError("training epochs must be positive integers")
    if len(valid) < 6:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(valid, 6)
    starts = np.flatnonzero(windows.all(axis=1)) + 1
    if not len(starts):
        return None

    if epoch is None:
        bits = sha256(f"20261210:{key}".encode()).digest()[:8]
    else:
        draw = sha256(f"expose-v1|{epoch}|{key}".encode()).digest()
        if draw[0] >= 128:
            return None
        bits = draw[8:16]
    return int(starts[int.from_bytes(bits, "big") % len(starts)])


def with_gap(audio, start: int | None) -> np.ndarray:
    """Copy a [time, features] array and zero four internal slots, if requested."""
    out = np.array(audio, copy=True)
    if out.ndim != 2:
        raise ValueError("audio must be [time, features]")
    if start is not None:
        if not 1 <= start <= len(out) - 5:
            raise ValueError("both boundary slots must remain visible")
        out[start:start + 4] = 0
    return out
