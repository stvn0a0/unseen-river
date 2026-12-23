"""The rank score, close-date pairs and ranges made by resampling river basins."""

import numpy as np

MIN_PAIRS = 10
DAYS_IN_YEAR = 365


def rank_agreement(pred: np.ndarray, level: np.ndarray, pair_mask: np.ndarray | None = None) -> float:
    """Kendall rank agreement between predicted and measured order for one camera.

    Pairs with equal levels are left out, and a tied prediction earns nothing.
    pair_mask is an optional n x n bool array choosing which pairs count.
    Returns NaN when fewer than MIN_PAIRS pairs have different levels.
    Raises ValueError if any prediction or level is NaN or infinite, so that a
    broken model can't pass for a flat river, or if the two are not 1-D arrays of
    the same length.
    """
    if pred.ndim != 1 or pred.shape != level.shape:
        raise ValueError("pred and level must be 1-D and the same length")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(level))):
        raise ValueError("pred and level must be finite")
    i, j = np.triu_indices(len(level), 1)
    if pair_mask is not None:
        keep = pair_mask[i, j]
        i, j = i[keep], j[keep]
    truth = np.sign(level[i] - level[j])
    pairs = np.count_nonzero(truth)
    if pairs < MIN_PAIRS:
        return float("nan")
    return float(np.sum(np.sign(pred[i] - pred[j]) * truth) / pairs)


def close_date_mask(days_of_year: np.ndarray, within: int = 30) -> np.ndarray:
    """n x n bool array: True where two calendar days are at most `within` apart.

    The distance wraps at New Year, whatever the years of the two photos.
    """
    gap = np.abs(days_of_year[:, None] - days_of_year[None, :])
    return np.minimum(gap, DAYS_IN_YEAR - gap) <= within


def pairs_right(tau: float) -> float:
    """Share of pairs put in the right order that a rank agreement stands for."""
    return (1 + tau) / 2


def basin_range(
    values: np.ndarray, basins: list[str], draws: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """Median over cameras with its 95% range, as (median, low, high).

    Each draw picks as many basins as there are, with replacement, and pools all
    their cameras. Cameras with no score (NaN) are dropped first.
    Raises ValueError if that leaves none.
    """
    scored = ~np.isnan(values)
    if not scored.any():
        raise ValueError("no camera has a score")
    values = values[scored]
    names, which = np.unique(np.asarray(basins)[scored], return_inverse=True)
    groups = [values[which == k] for k in range(len(names))]
    rng = np.random.default_rng(seed)
    medians = [
        np.median(np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]))
        for _ in range(draws)
    ]
    low, high = np.percentile(medians, [2.5, 97.5])
    return float(np.median(values)), float(low), float(high)
