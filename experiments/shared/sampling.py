"""Random-key conventions for matched policy comparisons."""

from jax import random


def scenario_keys(seed: int, scenario_index: int, *, count: int):
    """Split a stable scenario key for rollout and independent parameter banks.

    Every policy in a scenario receives the same keys.

    Args:
        seed: int
            Evaluation seed.
        scenario_index: int
            Index in the complete configured scenario grid, so a subset keeps its original draws.
        count: int
            Number of keys.

    Returns:
        Array
            ``count`` keys split from ``fold_in(PRNGKey(seed), scenario_index)``.
    """
    return random.split(random.fold_in(random.PRNGKey(seed), scenario_index), count)
