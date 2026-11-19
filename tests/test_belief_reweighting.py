from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.envs import create_linear_ssm
from robayesed.inference import effective_sample_size
from robayesed.inference import initialize_smc_belief
from robayesed.inference import make_cov_proposal
from robayesed.inference import nominal_log_weights_from_alpha
from robayesed.inference import prepend_tree
from robayesed.inference import resample_smc_belief
from robayesed.inference import systematic_resampling
from robayesed.inference import update_smc_belief
from robayesed.inference import weighted_mean
from robayesed.inference import weighted_quantiles
from robayesed.inference import weighted_variance
from robayesed.inference.rwmh import create_random_walk_kernel
from robayesed.inference.types import Kernel
from robayesed.policy import UniformPolicyHead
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

    step_keys = random.split(scan_key, num_time_steps)
    _, (designs, observations) = jax.lax.scan(
        f=step,
        init=(init_obs, init_design),
        xs=step_keys,
    )

    return theta_true, observations, designs


def _run_ibis(
    rng_key: Array,
    alpha: float,
    prior: Prior,
    likelihood: Likelihood,
    kernel: Kernel,
    observations: Array,
    designs: Array,
    init_obs: Array,
    num_time_steps: int,
    num_particles: int = 256,
    ess_threshold: float = 0.75,
) -> SMCBelief:
    def step(belief, args):
        step_key, observation, prev_observation, design, time_index = args
        resample_key, move_key = random.split(step_key)

        belief = update_smc_belief(
            alpha=alpha,
            likelihood=likelihood,
            next_observation=observation,
            belief=belief,
            observation=prev_observation,
            design=design,
        )

        ess = effective_sample_size(belief.log_weights)
        should_move = ess < ess_threshold * num_particles

        def true_fn(current_belief):
            current_belief = resample_smc_belief(
                rng_key=resample_key,
                belief=current_belief,
                resample_fn=systematic_resampling,
            )
            return kernel.apply(
                rng_key=move_key,
                alpha=alpha,
                prior=prior,
                likelihood=likelihood,
                belief=current_belief,
                observations=all_observations,
                designs=designs,
                time_index=time_index,
                objective="sibson",
            )

        def false_fn(current_belief):
            return current_belief, jnp.nan

        belief, _ = jax.lax.cond(
            pred=should_move,
            true_fun=true_fn,
            false_fun=false_fn,
            operand=belief,
        )
        return belief, belief

    prev_observations = jnp.vstack([init_obs, observations[:-1]])
    all_observations = jnp.vstack([init_obs, observations])

    rng_key, init_key, scan_key = random.split(rng_key, 3)
    init_belief = initialize_smc_belief(init_key, prior, num_particles)

    step_keys = random.split(scan_key, num_time_steps)
    time_indices = jnp.arange(num_time_steps, dtype=jnp.int32) + 1

    _, belief_history = jax.lax.scan(
        f=step,
        init=init_belief,
        xs=(
            step_keys,
            observations,
            prev_observations,
            designs,
            time_indices,
        ),
    )

    return prepend_tree(init_belief, belief_history)


def _belief_summaries(particles: Array, weights: Array) -> dict[str, Array]:
    probs = jnp.array([0.1, 0.5, 0.9])
    particles = particles[None, ...]
    weights = weights[None, ...]
    return {
        "mean": weighted_mean(particles, weights)[0],
        "variance": weighted_variance(particles, weights)[0],
        "quantiles": weighted_quantiles(particles, weights, probs)[0],
    }


def _direct_nominal_weights(belief: SMCBelief, alpha: float) -> Array:
    raw_weights = belief.weights * jnp.exp((1.0 - alpha) * belief.cumulative_loglik)
    return raw_weights / jnp.sum(raw_weights)


def test_smc_nominal_belief_deterministic_reweighting() -> None:
    alpha = 0.35
    num_particles = 1024

    num_time_steps = 5
    ssm = create_linear_ssm()

    policy = UniformPolicyHead(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    kernel = create_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=0.5),
        num_moves=5,
    )

    rng_key = random.PRNGKey(7)
    traj_key, belief_key = random.split(rng_key)

    _, observations, designs = _generate_trajectory(
        rng_key=traj_key,
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        policy=policy,
        init_obs=ssm.likelihood.init(random.PRNGKey(0)),
        num_time_steps=num_time_steps,
    )

    alpha_beliefs = _run_ibis(
        rng_key=belief_key,
        alpha=alpha,
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        kernel=kernel,
        observations=observations,
        designs=designs,
        init_obs=ssm.likelihood.init(random.PRNGKey(0)),
        num_time_steps=num_time_steps,
        num_particles=num_particles,
        ess_threshold=0.75,
    )

    assert alpha_beliefs.particles.shape[0] == num_time_steps + 1

    for time_index in range(num_time_steps + 1):
        alpha_belief = jax.tree.map(lambda x: x[time_index], alpha_beliefs)
        _, recovered_nominal_weights = nominal_log_weights_from_alpha(alpha_belief, alpha)
        direct_nominal_weights = _direct_nominal_weights(
            belief=alpha_belief,
            alpha=alpha,
        )

        assert jnp.allclose(
            recovered_nominal_weights,
            direct_nominal_weights,
            atol=1e-3,
            rtol=1e-3,
        )

        recovered = _belief_summaries(
            alpha_belief.particles,
            recovered_nominal_weights,
        )
        direct = _belief_summaries(
            alpha_belief.particles,
            direct_nominal_weights,
        )

        assert jnp.allclose(recovered["mean"], direct["mean"], atol=1e-3, rtol=1e-3)
        assert jnp.allclose(recovered["variance"], direct["variance"], atol=1e-3, rtol=1e-3)
        assert jnp.allclose(recovered["quantiles"], direct["quantiles"], atol=1e-3, rtol=1e-3)
