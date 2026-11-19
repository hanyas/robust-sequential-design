"""Stationarity check for the log-space random-walk MH kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random

from robayesed.envs import CartpoleLikelihood
from robayesed.envs import LogNormalPrior
from robayesed.inference import create_log_random_walk_kernel
from robayesed.inference import make_cov_proposal
from robayesed.types import SMCBelief


def test_log_random_walk_kernel_targets_log_normal_prior() -> None:
    log_mean = jnp.array([0.2, -0.3, 0.4])
    log_sigma = jnp.array([0.5, 0.4, 0.3])
    prior = LogNormalPrior(log_mean=log_mean, log_cov=jnp.diag(log_sigma**2))
    likelihood = CartpoleLikelihood()

    num_particles = 2048
    rng_key = random.PRNGKey(0)
    init_key, move_key = random.split(rng_key)

    # Start the chains one log-unit off-target so the test proves
    # convergence to the target, not preservation of the start.
    z = log_mean + 1.0 + log_sigma * random.normal(init_key, (num_particles, 3))
    particles = jnp.exp(z)
    belief = SMCBelief(
        particles=particles,
        log_weights=jnp.full((num_particles,), -jnp.log(num_particles)),
        weights=jnp.ones(num_particles) / num_particles,
        ancestors=jnp.arange(num_particles, dtype=jnp.int32),
        log_prior=jax.vmap(prior.log_prob)(particles),
        cumulative_loglik=jnp.zeros(num_particles),
    )

    kernel = create_log_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=1.0),
        num_moves=200,
    )
    moved, acceptance = kernel.apply(
        rng_key=move_key,
        alpha=0.5,
        prior=prior,
        likelihood=likelihood,
        belief=belief,
        observations=jnp.zeros((2, likelihood.obs_dim)),
        designs=jnp.zeros((1, likelihood.design_dim)),
        time_index=0,
        objective="sibson",
    )
    assert acceptance > 0.15

    log_particles = jnp.log(moved.particles)
    assert jnp.allclose(jnp.mean(log_particles, axis=0), log_mean, atol=0.08)
    assert jnp.allclose(jnp.std(log_particles, axis=0), log_sigma, atol=0.08)

    # 10% / 50% / 90% quantiles of log theta against the Gaussian closed form.
    probs = jnp.array([0.1, 0.5, 0.9])
    normal_quantiles = jnp.array([-1.2816, 0.0, 1.2816])
    expected = log_mean[None, :] + normal_quantiles[:, None] * log_sigma[None, :]
    empirical = jnp.quantile(log_particles, probs, axis=0)
    assert jnp.allclose(empirical, expected, atol=0.12)

    # The kernel must keep the belief bookkeeping consistent with the
    # moved particles; cumulative_loglik stays zero without data.
    assert jnp.allclose(moved.log_prior, jax.vmap(prior.log_prob)(moved.particles), atol=1e-4)
    assert jnp.allclose(moved.cumulative_loglik, 0.0)
