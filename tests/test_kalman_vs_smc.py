"""Compare tractable Kalman inference against generic IBIS on the linear model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.envs import create_linear_ssm
from robayesed.envs.types import SSM
from robayesed.inference import effective_sample_size
from robayesed.inference import initialize_kalman_belief
from robayesed.inference import initialize_smc_belief
from robayesed.inference import make_cov_proposal
from robayesed.inference import resample_smc_belief
from robayesed.inference import systematic_resampling
from robayesed.inference import update_kalman_belief
from robayesed.inference import update_smc_belief
from robayesed.inference.rwmh import create_random_walk_kernel
from robayesed.inference.types import Kernel
from robayesed.policy import UniformPolicyHead
from robayesed.types import KalmanBelief
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


def _generate_trajectory(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: UniformPolicyHead,
    init_obs: Array,
    num_time_steps: int,
) -> tuple[Array, Array, Array]:
    rng_key, theta_key, scan_key = random.split(rng_key, 3)
    theta_true = prior.sample(theta_key, sample_shape=())

    def step(carry, step_key):
        prev_obs, prev_design = carry
        policy_key, obs_key = random.split(step_key)
        design = policy.sample(policy_key, prev_obs.shape[:-1])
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
    alpha: float = 1.0,
) -> KalmanBelief:
    """Sequential Kalman filter over the full trajectory."""
    prior = ssm.prior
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

    init_belief = initialize_kalman_belief(prior)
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
    alpha: float = 1.0,
    num_particles: int = 2048,
    ess_threshold: float = 0.75,
) -> SMCBelief:
    """IBIS loop returning the stacked SMC belief history."""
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
                objective="sibson",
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


def test_ibis_matches_kalman_posterior() -> None:
    alpha = 1.0
    num_time_steps = 10
    num_particles = 4096

    ssm = create_linear_ssm()

    policy = UniformPolicyHead(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    kernel = create_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=0.5),
        num_moves=5,
    )

    rng_key = random.PRNGKey(0)
    _, observations, designs = _generate_trajectory(
        rng_key=rng_key,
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
        num_particles=num_particles,
    )

    # Compare final posterior mean and variance at each timestep
    kalman_means = kalman_history.mean  # (num_time_steps, theta_dim)
    kalman_vars = jax.vmap(jnp.diag)(kalman_history.cov)  # (num_time_steps, theta_dim)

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
