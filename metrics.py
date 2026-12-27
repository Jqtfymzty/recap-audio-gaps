"""Paired estimates over clips, with uncertainty clustered by source video."""
import numpy as np

METRICS = ("mae", "non0_acc2", "has0_acc2", "acc7")


def paired_difference(y, reference, candidate, videos, draws=5000, seed=20261211):
    """Candidate minus reference, averaging metric values across fixed seeds.

    Both prediction arrays must have matching [seeds, clips] axes. Each
    bootstrap draw resamples entire videos. Scores remain clip-weighted.
    Returns (point, lower bound, upper bound) in METRICS order.
    """
    y = np.asarray(y, dtype=float)
    ref = np.asarray(reference, dtype=float)
    alt = np.asarray(candidate, dtype=float)
    videos = np.asarray(videos)
    if y.ndim != 1 or videos.shape != y.shape or not y.size:
        raise ValueError("each clip needs a target and video identifier")
    if ref.ndim != 2 or not len(ref) or alt.shape != ref.shape or ref.shape[1] != len(y):
        raise ValueError("expected aligned [seeds, clips] predictions")
    if not all(np.isfinite(v).all() for v in (y, ref, alt)):
        raise ValueError("non-finite target or prediction")
    nonzero = y != 0
    if not nonzero.any() or draws < 1:
        raise ValueError("need at least one non-neutral clip and one draw")

    def contributions(p):
        # Form errors and hits separately for each seed, then average those.
        return np.stack([
            np.abs(p - y),
            100 * (((p > 0) == (y > 0)) & nonzero),
            100 * ((p >= 0) == (y >= 0)),
            100 * (np.rint(p.clip(-3, 3)) == np.rint(y.clip(-3, 3))),
        ], axis=-1).mean(axis=0)

    unique, index = np.unique(videos, return_inverse=True)
    n = len(unique)
    sums = np.zeros((n, len(METRICS)))
    np.add.at(sums, index.reshape(-1), contributions(alt) - contributions(ref))
    counts = np.bincount(index.ravel())
    denominator = np.repeat(counts[:, None], len(METRICS), axis=1)
    denominator[:, 1] = np.bincount(index.ravel()[nonzero], minlength=n)
    point = sums.sum(0) / denominator.sum(0)

    rng = np.random.default_rng(seed)
    samples = np.empty((draws, len(METRICS)))
    filled = 0
    # A video may contain only neutral clips. Replace such draws for the
    # non-neutral metric alone so the other three estimates stay unconditional.
    for i in range(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        den = weights @ denominator
        samples[i] = (weights @ sums) / np.maximum(den, 1)
        if den[1]:
            samples[filled, 1] = samples[i, 1]
            filled += 1
    while filled < draws:
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        den = weights @ denominator[:, 1]
        if den:
            samples[filled, 1] = (weights @ sums[:, 1]) / den
            filled += 1
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return point, low, high
