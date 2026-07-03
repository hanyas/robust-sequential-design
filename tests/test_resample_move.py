"""Resample-move construction: the move kernel must see resampled particles.

``SMCBeliefDynamics.update_belief`` gates the rejuvenation on its own
``ess_threshold``, but the inner ``resample_smc_belief`` used to re-check
against its default of 0.75 — so for a user threshold above 0.75 the MCMC
move could run on non-uniform-weight particles, invalidating the
resample-move construction. This test fires the gate with an ESS fraction
of 0.8 under a threshold of 0.9 and asserts, via a recording stub kernel,
that the cloud handed to the move kernel has been resampled to uniform
weights (ESS fraction exactly 1).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.envs import LogNormalPrior
from rsed.envs import SMCBeliefDynamics
from rsed.inference import effective_sample_size
from rsed.inference import systematic_resampling
from rsed.types import SMCBelief


class _FlatLikelihood(NamedTuple):
    """Likelihood that is constant in theta, so reweighting is a no-op."""

    obs_dim: int = 1
    design_dim: int = 1
    param_dim: int = 1

    def log_prob(self, next_observation: Array, theta: Array, observation: Array, design: Array) -> Array:
        return jnp.asarray(0.0)


class _RecordingKernel(NamedTuple):
    """Move kernel that reports the ESS fraction of the cloud it receives."""

    def apply(self, rng_key, alpha, prior, likelihood, belief, observations, designs, time_index):
        num_particles = belief.particles.shape[0]
        return belief, effective_sample_size(belief.log_weights) / num_particles


def test_move_kernel_receives_resampled_particles() -> None:
    num_particles = 100
    # Two weight groups engineered to give ESS / N = 0.8 exactly:
    # 50 particles share mass 0.75, 50 share mass 0.25.
    weights = jnp.concatenate([jnp.full((50,), 0.75 / 50), jnp.full((50,), 0.25 / 50)])
    particles = jnp.exp(0.1 * random.normal(random.PRNGKey(0), (num_particles, 1)))
    belief = SMCBelief(
        particles=particles,
        log_weights=jnp.log(weights),
        weights=weights,
        ancestors=jnp.arange(num_particles, dtype=jnp.int32),
        log_prior=jnp.zeros(num_particles),
        cumulative_loglik=jnp.zeros(num_particles),
    )

    dynamics = SMCBeliefDynamics(
        prior=LogNormalPrior(log_mean=jnp.zeros(1), log_cov=jnp.eye(1)),
        likelihood=_FlatLikelihood(),
        kernel=_RecordingKernel(),
        ess_threshold=0.9,
        resample_fn=systematic_resampling,
        num_particles=num_particles,
    )

    next_belief, info = dynamics.update_belief(
        rng_key=random.split(random.PRNGKey(1), 1),
        alpha=0.5,
        belief=jax.tree.map(lambda x: x[None], belief),
        observations=jnp.zeros((1, 2, 1)),
        designs=jnp.zeros((1, 1, 1)),
        time_index=1,
    )

    # The gate fired (0.8 < 0.9) ...
    assert bool(info.resampled[0])
    # ... and the kernel saw a resampled, uniform-weight cloud. Before the
    # threshold pass-through the inner check used its 0.75 default, skipped
    # the resample, and the kernel saw ESS / N = 0.8 instead.
    assert jnp.allclose(info.move_acceptance[0], 1.0)
    assert jnp.allclose(next_belief.weights[0], 1.0 / num_particles)
