"""Moment-matched independence MH against the conjugate Kalman posterior.

The independence kernel proposes i.i.d. draws from a Gaussian matched to
the entry cloud and corrects with the asymmetric Hastings ratio, so any
error in the ratio (a dropped reverse term, a stale proposal density)
shifts the stationary distribution. Running IBIS with the kernel on the
linear-in-theta pendulum model and comparing against the closed-form
Kalman filter checks the ratio at alpha = 1 and, separately, on the
alpha-tilted target.
"""

from __future__ import annotations

import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import pytest

from rsed.envs import create_pendulum_ssm
from rsed.envs.types import SSM
from rsed.inference import create_independence_kernel
from rsed.inference import effective_sample_size
from rsed.inference import initialize_kalman_belief
from rsed.inference import initialize_smc_belief
from rsed.inference import resample_smc_belief
from rsed.inference import systematic_resampling
from rsed.inference import update_kalman_belief
from rsed.inference import update_smc_belief
from rsed.policy import RecurrentHistoryUniformPolicy
from rsed.types import KalmanBelief
from rsed.inference.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


def _generate_trajectory(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: RecurrentHistoryUniformPolicy,
    init_obs: Array,
    num_time_steps: int,
) -> tuple[Array, Array, Array]:
    rng_key, theta_key, scan_key = random.split(rng_key, 3)
    theta_true = prior.sample(theta_key, sample_shape=())

    def step(carry, step_key):
        prev_obs, prev_design = carry
        policy_key, obs_key = random.split(step_key)
        _, design, _ = policy.sample(policy_key, None, prev_obs, prev_design)
        next_obs = likelihood.sample(obs_key, theta_true, prev_obs, design)
        return (next_obs, design), (design, next_obs)

    init_design = jnp.zeros((policy.dim,))
    _, (designs, observations) = jax.lax.scan(
        f=step,
        init=(init_obs, init_design),
        xs=random.split(scan_key, num_time_steps),
    )
    return theta_true, observations, designs


def _run_kalman(
    ssm: SSM,
    observations: Array,
    designs: Array,
    alpha: float,
) -> KalmanBelief:
    likelihood = ssm.likelihood
    init_obs = likelihood.init(random.PRNGKey(0))
    prev_observations = jnp.vstack([init_obs, observations[:-1]])

    def step(belief: KalmanBelief, xs) -> tuple[KalmanBelief, KalmanBelief]:
        next_observation, observation, design = xs
        belief = update_kalman_belief(
            alpha=alpha,
            belief=belief,
            likelihood=likelihood,
            next_observation=next_observation,
            observation=observation,
            design=design,
        )
        return belief, belief

    init_belief = initialize_kalman_belief(ssm.prior)
    _, belief_history = jax.lax.scan(
        f=step,
        init=init_belief,
        xs=(observations, prev_observations, designs),
    )
    return belief_history


def _run_ibis(
    ssm: SSM,
    observations: Array,
    designs: Array,
    num_time_steps: int,
    kernel: Kernel,
    alpha: float,
    num_particles: int = 4096,
    ess_threshold: float = 0.75,
) -> SMCBelief:
    prior = ssm.prior
    likelihood = ssm.likelihood
    init_obs = likelihood.init(random.PRNGKey(0))
    all_observations = jnp.vstack([init_obs[None], observations])
    prev_observations = all_observations[:-1]

    rng_key = random.PRNGKey(1)
    rng_key, init_key, scan_key = random.split(rng_key, 3)
    init_belief = initialize_smc_belief(init_key, prior, num_particles)

    def step(belief, args):
        step_key, next_observation, observation, design, time_index = args
        resample_key, move_key = random.split(step_key)

        belief = update_smc_belief(
            alpha=alpha,
            likelihood=likelihood,
            next_observation=next_observation,
            belief=belief,
            observation=observation,
            design=design,
        )

        ess = effective_sample_size(belief.log_weights)
        should_move = ess < ess_threshold * num_particles

        def true_fn(b):
            b = resample_smc_belief(rng_key=resample_key, belief=b, resample_fn=systematic_resampling)
            new_b, _ = kernel.apply(
                rng_key=move_key,
                alpha=alpha,
                prior=prior,
                likelihood=likelihood,
                belief=b,
                observations=all_observations,
                designs=designs,
                time_index=time_index,
            )
            return new_b

        belief = jax.lax.cond(should_move, true_fn, lambda b: b, belief)
        return belief, belief

    step_keys = random.split(scan_key, num_time_steps)
    time_indices = jnp.arange(num_time_steps, dtype=jnp.int32) + 1

    _, belief_history = jax.lax.scan(
        f=step,
        init=init_belief,
        xs=(step_keys, observations, prev_observations, designs, time_indices),
    )
    return belief_history


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_independence_kernel_matches_kalman_posterior(alpha: float) -> None:
    num_time_steps = 10

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    policy = RecurrentHistoryUniformPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    kernel = create_independence_kernel(num_moves=5)

    _, observations, designs = _generate_trajectory(
        rng_key=random.PRNGKey(0),
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        policy=policy,
        init_obs=ssm.likelihood.init(random.PRNGKey(0)),
        num_time_steps=num_time_steps,
    )

    kalman_history = _run_kalman(ssm, observations, designs, alpha=alpha)
    ibis_history = _run_ibis(
        ssm,
        observations,
        designs,
        num_time_steps=num_time_steps,
        kernel=kernel,
        alpha=alpha,
    )

    kalman_means = kalman_history.mean
    kalman_vars = jax.vmap(jnp.diag)(kalman_history.cov)

    ibis_means = jnp.einsum("tn,tnd->td", ibis_history.weights, ibis_history.particles)
    ibis_vars = jnp.einsum(
        "tn,tnd->td",
        ibis_history.weights,
        (ibis_history.particles - ibis_means[:, None, :]) ** 2,
    )

    assert jnp.allclose(
        ibis_means, kalman_means, atol=0.15
    ), f"Posterior means differ:\n  IBIS:   {ibis_means[-1]}\n  Kalman: {kalman_means[-1]}"
    assert jnp.allclose(
        ibis_vars, kalman_vars, atol=0.05
    ), f"Posterior variances differ:\n  IBIS:   {ibis_vars[-1]}\n  Kalman: {kalman_vars[-1]}"
