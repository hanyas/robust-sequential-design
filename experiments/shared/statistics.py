"""Resampling primitives; each study retains its own estimands and interval rules."""

from collections.abc import Iterator

import numpy as np


def bootstrap_indices(
    num_samples: int, num_draws: int, seed: int, *, compact: bool = False
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield paired bootstrap indices in bounded chunks.

    Args:
        num_samples: int
            Number of samples to resample, at least two.
        num_draws: int
            Number of bootstrap replicates.
        seed: int
            Random seed.
        compact: bool
            Use the smallest sufficient unsigned integer dtype for the indices.

    Returns:
        Iterator[tuple[int, int, np.ndarray]]
            Chunks ``(start, stop, indices)`` of at most 128 replicates, indices of shape
            (stop - start, num_samples).
    """
    if num_samples < 2 or num_draws < 1:
        raise ValueError("bootstrap requires at least two samples and one draw")
    rng = np.random.default_rng(seed)
    dtype = (np.uint16 if num_samples <= np.iinfo(np.uint16).max else np.uint32) if compact else np.int64
    for start in range(0, num_draws, 128):
        stop = min(start + 128, num_draws)
        yield start, stop, rng.integers(0, num_samples, size=(stop - start, num_samples), dtype=dtype)


def paired_mean_summary(
    values: np.ndarray, *, num_draws: int, seed: int, compact: bool = False
) -> list[dict[str, float]]:
    """Summarize each row with the same trajectory-resampling convention.

    Args:
        values: np.ndarray
            Finite matrix, shape (rows, samples).
        num_draws: int
            Number of bootstrap replicates.
        seed: int
            Random seed; all rows share the resampled indices.
        compact: bool
            Use the smallest sufficient unsigned integer dtype for the indices.

    Returns:
        list[dict[str, float]]
            Per row, the sample ``mean`` and the 95% percentile interval ``lower`` and ``upper``.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a finite two-dimensional sample matrix")
    draws = np.empty((len(values), num_draws), dtype=np.float64)
    for start, stop, indices in bootstrap_indices(values.shape[1], num_draws, seed, compact=compact):
        draws[:, start:stop] = np.mean(values[:, indices], axis=2, dtype=np.float64)
    return [
        {
            "mean": float(np.mean(row, dtype=np.float64)),
            "lower": float(np.quantile(samples, 0.025)),
            "upper": float(np.quantile(samples, 0.975)),
        }
        for row, samples in zip(values, draws, strict=True)
    ]


def crossed_bootstrap_means(values: np.ndarray, *, num_draws: int, seed: int) -> dict[str, np.ndarray]:
    """Resample training rows and shared evaluation-bank columns separately.

    Args:
        values: np.ndarray
            Finite matrix with shape (training seeds, evaluation seeds).
            For a paired comparison, pass the matrix of differences. Calls
            with the same shape, seed and draw count use the same indices.
        num_draws: int
            Positive number of bootstrap replicates.
        seed: int
            Random seed for the paired resampling plan.

    Returns:
        dict[str, np.ndarray]
            Means from resampling both axes, training rows alone, and
            evaluation columns alone. The latter two are conditional
            sensitivity analyses, not an additive variance decomposition.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("crossed bootstrap requires a finite matrix with at least two rows and columns")
    if num_draws < 1:
        raise ValueError("bootstrap draw count must be positive")
    rng = np.random.default_rng(seed)
    rows = rng.integers(values.shape[0], size=(num_draws, values.shape[0]))
    columns = rng.integers(values.shape[1], size=(num_draws, values.shape[1]))
    joint = np.empty(num_draws)
    for start in range(0, num_draws, 128):
        stop = min(start + 128, num_draws)
        joint[start:stop] = values[rows[start:stop, :, None], columns[start:stop, None, :]].mean(axis=(1, 2))
    return {
        "joint": joint,
        "training": values.mean(axis=1)[rows].mean(axis=1),
        "evaluation": values.mean(axis=0)[columns].mean(axis=1),
    }


def pooled_lower_tail_mean(
    values: np.ndarray, tail_fractions: np.ndarray, *, bank_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Exact empirical lower-tail CVaR after pooling equally sized banks.

    Ties and noninteger tail sizes take fractional mass at the tail boundary.

    Args:
        values: np.ndarray
            Finite scores, shape (banks, trajectories).
        tail_fractions: np.ndarray
            Tail fractions in (0, 1].
        bank_counts: np.ndarray | None
            Bank multiplicities per resample, shape (resamples, banks); one copy of each bank by default.

    Returns:
        np.ndarray
            Mean of the pooled lowest scores, shape (resamples, tail fractions).
    """
    values = np.asarray(values, dtype=np.float64)
    fractions = np.asarray(tail_fractions, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("values must be a finite nonempty bank-by-trajectory matrix")
    if fractions.ndim != 1 or not len(fractions) or not np.isfinite(fractions).all() or np.any((fractions <= 0) | (fractions > 1)):
        raise ValueError("tail fractions must be in (0, 1]")
    banks, trajectories = values.shape
    counts = np.ones((1, banks), dtype=np.int64) if bank_counts is None else np.asarray(bank_counts)
    if (counts.ndim != 2 or counts.shape[1] != banks or len(counts) < 1
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or np.any(counts != np.floor(counts)) or np.any(counts.sum(axis=1) <= 0)):
        raise ValueError("bank counts must be nonnegative integer rows with positive total")
    counts = counts.astype(np.int64)
    order = np.argsort(values, axis=None, kind="stable")
    sorted_values = values.ravel()[order]
    membership = np.eye(banks, dtype=np.int64)[order // trajectories]
    cumulative_count = np.vstack((np.zeros((1, banks), dtype=np.int64), membership.cumsum(axis=0)))
    cumulative_sum = np.vstack((np.zeros((1, banks)), (membership * sorted_values[:, None]).cumsum(axis=0)))
    targets = counts.sum(axis=1)[:, None] * trajectories * fractions[None]
    lower = np.zeros(targets.shape, dtype=np.int64)
    upper = np.full(targets.shape, values.size, dtype=np.int64)
    weights = counts[:, None, :]
    while np.any(upper-lower > 1):
        middle = (lower+upper)//2
        below = np.sum(cumulative_count[middle]*weights, axis=-1) < targets
        lower = np.where(below, middle, lower)
        upper = np.where(below, upper, middle)
    before = upper-1
    remaining = targets-np.sum(cumulative_count[before]*weights, axis=-1)
    return (np.sum(cumulative_sum[before]*weights, axis=-1) + remaining*sorted_values[before])/targets


def crossed_bootstrap_lower_tail(
    values: np.ndarray, tail_fractions: np.ndarray, *, num_draws: int, seed: int,
) -> dict[str, np.ndarray]:
    """Mean of per-trained-policy CVaRs, recomputed under crossed resampling.

    Banks are pooled within each trained policy before selecting its lower tail. The resampling
    plan matches ``crossed_bootstrap_means`` for the same shape, seed and draw count.

    Args:
        values: np.ndarray
            Finite scores, shape (training seeds, evaluation banks, trajectories).
        tail_fractions: np.ndarray
            Tail fractions in (0, 1].
        num_draws: int
            Number of bootstrap replicates.
        seed: int
            Random seed for the resampling plan.

    Returns:
        dict[str, np.ndarray]
            The ``estimate`` per tail fraction, its ``per_training_seed`` values and the ``joint``
            bootstrap draws of shape (draws, tail fractions).
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or min(values.shape[:2]) < 2 or values.shape[2] < 1 or not np.isfinite(values).all():
        raise ValueError("crossed tail bootstrap needs finite training-by-bank-by-trajectory values and at least two training seeds and banks")
    if not isinstance(num_draws, (int, np.integer)) or num_draws < 1:
        raise ValueError("bootstrap draws must be positive")
    seeds, banks = values.shape[:2]
    rng = np.random.default_rng(seed)
    rows = rng.integers(seeds, size=(num_draws, seeds))
    columns = rng.integers(banks, size=(num_draws, banks))
    row_counts = np.eye(seeds, dtype=np.int64)[rows].sum(axis=1)
    column_counts = np.eye(banks, dtype=np.int64)[columns].sum(axis=1)
    per_seed = np.asarray([pooled_lower_tail_mean(v, tail_fractions)[0] for v in values])
    joint = np.zeros((num_draws, per_seed.shape[1]))
    for i, v in enumerate(values):
        # Recompute the pooled lower tail in every resample, rather than
        # averaging bank-level CVaRs or bootstrapping fixed tail membership.
        tails = pooled_lower_tail_mean(v, tail_fractions, bank_counts=column_counts)
        joint += tails * row_counts[:, i, None] / seeds
    return {"estimate": per_seed.mean(axis=0), "per_training_seed": per_seed, "joint": joint}
