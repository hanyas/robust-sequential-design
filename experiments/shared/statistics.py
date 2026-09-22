"""Resampling primitives; each study retains its own estimands and interval rules."""

from collections.abc import Iterator

import numpy as np


def bootstrap_indices(
    num_samples: int, num_draws: int, seed: int, *, compact: bool = False
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield paired bootstrap indices in bounded chunks.

    The integer dtype is explicit because it changes NumPy's random stream.
    Compact indices preserve the random stream used by historical linear reports.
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
    """Summarize each row with the same trajectory-resampling convention."""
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
