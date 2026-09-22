"""Random-key conventions for matched policy comparisons."""

from jax import random


def scenario_keys(seed: int, scenario_index: int, *, count: int):
    """Split a stable scenario key for rollout and independent parameter banks.

    Use the index in the complete configured scenario grid. Selecting fewer
    scenarios then preserves their original draws. Every policy in a scenario
    receives the same rollout key and contrast bank.
    """
    return random.split(random.fold_in(random.PRNGKey(seed), scenario_index), count)
