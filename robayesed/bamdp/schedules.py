"""Training-epoch schedules for the SAC entropy multiplier."""

from __future__ import annotations

import math
from typing import Callable

import jax.numpy as jnp
from jax import Array

EntropySchedule = Callable[[int], float | Array]


def exponential_entropy_schedule(
    *,
    init_value: float = 0.1,
    final_value: float = 0.01,
    decay_epochs: int = 2500,
) -> EntropySchedule:
    """Decrease continuously, reaching a reference value after ``decay_epochs``.

    ``final_value`` is a reference value, not a floor: the same exponential
    decay continues beyond that epoch. There is no initial hold or clipping.
    Defaults give 0.1 at epoch 0, 0.01 at 2500, and 0.001 at 5000.
    This schedules the entropy multiplier, not the policy's measured entropy.

    Args:
        init_value: float
            Finite positive entropy multiplier at learning epoch zero.
        final_value: float
            Finite positive multiplier at ``decay_epochs``. Must be smaller
            than ``init_value``; decay continues beyond this value.
        decay_epochs: int
            Positive number of learning epochs to reach ``final_value``,
            excluding replay warm-up.

    Returns:
        EntropySchedule
            Callable mapping a zero-based learning epoch to a scalar
            exponentially decaying entropy multiplier.
    """
    for name, value in (("init_value", init_value), ("final_value", final_value)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if final_value >= init_value:
        raise ValueError("final_value must be smaller than init_value for a decreasing schedule")
    if type(decay_epochs) is not int or decay_epochs <= 0:
        raise ValueError("decay_epochs must be a positive integer")
    log_decay = (math.log(final_value) - math.log(init_value)) / decay_epochs

    def schedule(epoch: int) -> Array:
        return init_value * jnp.exp(log_decay * jnp.asarray(epoch))

    return schedule


def cosine_entropy_schedule(
    *,
    init_value: float = 0.1,
    final_value: float = 0.01,
    hold_epochs: int = 250,
    decay_epochs: int = 1000,
) -> EntropySchedule:
    """Hold the initial multiplier, decay smoothly, then hold the final value.

    Epochs are zero-based learning epochs, excluding replay warm-up. The
    decay starts at ``hold_epochs`` and ends at ``hold_epochs + decay_epochs``.
    This schedules the regularization coefficient, not the policy's entropy.

    Args:
        init_value: float
            Finite positive entropy multiplier during the initial hold.
        final_value: float
            Finite positive entropy multiplier after the cosine transition.
        hold_epochs: int
            Nonnegative number of learning epochs to hold ``init_value``.
        decay_epochs: int
            Positive number of learning epochs for the cosine transition
            from ``init_value`` to ``final_value``.

    Returns:
        EntropySchedule
            Callable mapping a zero-based learning epoch to a scalar entropy
            multiplier, held constant before and after the transition.
    """
    for name, value in (("init_value", init_value), ("final_value", final_value)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if type(hold_epochs) is not int or hold_epochs < 0:
        raise ValueError("hold_epochs must be a nonnegative integer")
    if type(decay_epochs) is not int or decay_epochs <= 0:
        raise ValueError("decay_epochs must be a positive integer")

    def schedule(epoch: int) -> Array:
        progress = jnp.clip((epoch - hold_epochs) / decay_epochs, 0.0, 1.0)
        return final_value + 0.5 * (init_value - final_value) * (1.0 + jnp.cos(jnp.pi * progress))

    return schedule


def entropy_schedule_value(schedule: EntropySchedule, epoch: int) -> Array:
    """Validate a schedule's value before it reaches a compiled update.

    Args:
        schedule: EntropySchedule
            Callable returning a finite positive scalar entropy multiplier.
            Invalid outputs raise ``ValueError``.
        epoch: int
            Zero-based learning epoch, excluding replay warm-up.

    Returns:
        Array
            Validated scalar entropy multiplier with float32 dtype.
    """
    value = jnp.asarray(schedule(epoch), dtype=jnp.float32)
    if value.ndim != 0 or not bool(jnp.isfinite(value) & (value > 0)):
        raise ValueError(f"entropy_schedule must return a finite positive scalar at epoch {epoch}")
    return value
