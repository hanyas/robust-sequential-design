"""Inference-layer types: SMC bookkeeping containers and per-step diagnostics."""

from __future__ import annotations

from typing import NamedTuple

from jax import Array


class Cache(NamedTuple):
    """Pre-allocated buffers for the full observation and design histories.

    Used to avoid repeated memory allocation during the SMC forward sweep.
    Layout is particle-major so per-particle history slices are contiguous;
    this matches what both the belief update and history-set policy consume.

    Attributes:
        observations: Array
            Accumulated observations, (N, T+1, obs_dim).
        designs: Array
            Accumulated designs, (N, T, design_dim).
    """

    observations: Array
    designs: Array


class Particles(NamedTuple):
    """Collection of trajectory particles for SMC-based MDP control.

    Each particle carries the recurrent policy state, the current observation,
    and the most recent design.

    Attributes:
        carry: list[Array]
            Recurrent policy carry state for each particle (one entry per
            GRU cell, leading particle axis).
        observations: Array
            Current observations.
        designs: Array
            Most recent designs.
    """

    carry: list[Array]
    observations: Array
    designs: Array


class History(NamedTuple):
    """Weighted particle cloud produced by the SMC forward sweep.

    Accumulates one entry per time step. After smc_for_mdp, observations has
    length T+1 while all other fields have length T.

    Attributes:
        particles: Particles
            Particles at each time step.
        log_weights: Array
            Normalised log importance weights.
        weights: Array
            Normalised importance weights.
        ancestors: Array
            Resampling indices recorded at each step.
        rewards: Array
            Per-particle rewards at each step.
    """

    particles: Particles
    log_weights: Array
    weights: Array
    ancestors: Array
    rewards: Array


class HistoryInfo(NamedTuple):
    """Per-step diagnostics from the SMC history filter.

    Attributes:
        ess: Array
            Effective sample size at this step.
        resampled: Array
            Whether resampling was triggered at this step.
    """

    ess: Array
    resampled: Array


class BeliefMoments(NamedTuple):
    """Weighted posterior statistics computed from SMC particles.

    Attributes:
        mean: Array
            Weighted posterior mean.
        var: Array
            Weighted posterior variance.
        quantiles: Array
            Weighted posterior quantiles.
    """

    mean: Array
    var: Array
    quantiles: Array


class BeliefInfo(NamedTuple):
    """Per-step diagnostics produced during an SMC belief update.

    Attributes:
        ess: Array
            Effective sample size after reweighting.
        resampled: Array
            Whether resampling was triggered at this step.
        move_acceptance: Array
            MCMC move acceptance rate; NaN if no move was made.
    """

    ess: Array
    resampled: Array
    move_acceptance: Array
