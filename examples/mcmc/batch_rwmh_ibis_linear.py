"""Batched IBIS (RWMH kernel) on the linear model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.envs import create_linear_ssm
from robayesed.inference import effective_sample_size
from robayesed.inference import initialize_smc_belief
from robayesed.inference import make_cov_proposal
from robayesed.inference import prepend_tree
from robayesed.inference import resample_smc_belief
from robayesed.inference import systematic_resampling
from robayesed.inference import update_smc_belief
from robayesed.inference.rwmh import create_random_walk_kernel
from robayesed.inference.types import Kernel
from robayesed.policy import UniformPolicyHead
from robayesed.types import BeliefInfo
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


def generate_trajectory(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: UniformPolicyHead,
    init_obs: Array,
    num_time_steps: int,
) -> tuple[Array, Array, Array]:
    """Simulate one trajectory from a prior draw under uniformly random designs.

    Args:
        rng_key: Array
            Random key.
        prior: Prior
            Prior from which the true parameter is drawn.
        likelihood: Likelihood
            Observation model.
        policy: UniformPolicyHead
            Uniform design sampler.
        init_obs: Array
            Initial observation, shape (obs_dim,).
        num_time_steps: int
            Number of steps T.

    Returns:
        tuple[Array, Array, Array]
            ``(theta_true, observations, designs)``; observations have shape (T, obs_dim), excluding
            ``init_obs``, and designs shape (T, design_dim).
    """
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


def run_ibis(
    rng_key: Array,
    alpha: float,
    prior: Prior,
    likelihood: Likelihood,
    kernel: Kernel,
    observations: Array,  # (T, obs_dim)
    designs: Array,  # (T, design_dim)
    init_obs: Array,
    num_time_steps: int,
    num_particles: int = 256,
    ess_threshold: float = 0.75,
) -> tuple[SMCBelief, BeliefInfo]:
    """Run IBIS along one trajectory; ``batch_run_ibis`` vmaps it over trajectories.

    Args:
        rng_key: Array
            Random key.
        alpha: float
            Robustness parameter passed to the belief update and the move kernel.
        prior: Prior
            Parameter prior.
        likelihood: Likelihood
            Observation model.
        kernel: Kernel
            MCMC move kernel applied after resampling.
        observations: Array
            Observations, shape (T, obs_dim), excluding ``init_obs``.
        designs: Array
            Designs, shape (T, design_dim).
        init_obs: Array
            Initial observation, shape (obs_dim,).
        num_time_steps: int
            Number of steps T.
        num_particles: int
            Number of belief particles.
        ess_threshold: float
            ESS fraction below which particles are resampled and moved.

    Returns:
        tuple[SMCBelief, BeliefInfo]
            Beliefs stacked over T + 1 steps (prior first) and per-step diagnostics stacked over T steps.
    """

    all_observations = jnp.vstack([init_obs[None], observations])

    def step(belief, args) -> tuple[SMCBelief, tuple[SMCBelief, BeliefInfo]]:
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

        def true_fn(current_belief: SMCBelief) -> tuple[SMCBelief, Array]:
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

        def false_fn(current_belief: SMCBelief) -> tuple[SMCBelief, Array]:
            return current_belief, jnp.asarray(jnp.nan)

        belief, move_acceptance = jax.lax.cond(pred=should_move, true_fun=true_fn, false_fun=false_fn, operand=belief)
        info = BeliefInfo(ess=ess, resampled=should_move, move_acceptance=move_acceptance)
        return belief, (belief, info)

    prev_observations = all_observations[:-1]

    rng_key, init_key, scan_key = random.split(rng_key, 3)
    init_belief = initialize_smc_belief(init_key, prior, num_particles)

    step_keys = random.split(scan_key, num_time_steps)
    time_indices = jnp.arange(num_time_steps, dtype=jnp.int32) + 1

    _, (belief_history, info_history) = jax.lax.scan(
        f=step,
        init=init_belief,
        xs=(step_keys, observations, prev_observations, designs, time_indices),
    )
    return prepend_tree(init_belief, belief_history), info_history


# vmap lifts generate_trajectory and run_ibis over the batch dimension.
# All model/kernel arguments are shared (in_axes=None); only keys and data
# are per-trajectory (in_axes=0).

batch_generate_trajectory = jax.vmap(
    generate_trajectory,
    in_axes=(0, None, None, None, None, None),
)

batch_run_ibis = jax.vmap(
    run_ibis,
    in_axes=(0, None, None, None, None, 0, 0, None, None, None, None),
)


if __name__ == "__main__":
    batch_size = 16

    ssm = create_linear_ssm()
    prior = ssm.prior
    likelihood = ssm.likelihood
    init_obs = likelihood.init(random.PRNGKey(0))
    num_time_steps = 50

    policy = UniformPolicyHead(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    kernel = create_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=0.5),
        num_moves=5,
    )

    rng_key = random.PRNGKey(0)
    rng_key, traj_key, ibis_key = random.split(rng_key, 3)

    # (B,) keys — one per trajectory
    traj_keys = random.split(traj_key, batch_size)
    theta_true, observations, designs = batch_generate_trajectory(
        traj_keys, prior, likelihood, policy, init_obs, num_time_steps
    )
    # theta_true:   (B, theta_dim)
    # observations: (B, T, obs_dim)
    # designs:      (B, T, design_dim)

    ibis_keys = random.split(ibis_key, batch_size)
    beliefs, infos = batch_run_ibis(
        ibis_keys,
        0.75,
        prior,
        likelihood,
        kernel,
        observations,
        designs,
        init_obs,
        num_time_steps,
        256,
        0.75,
    )
    # beliefs.particles: (B, T+1, N, theta_dim)
    # infos.move_acceptance: (B, T)

    # Posterior mean per trajectory at the final time step
    final_particles = beliefs.particles[:, -1]  # (B, N, theta_dim)
    final_weights = beliefs.weights[:, -1]  # (B, N)
    posterior_means = jnp.einsum("bn,bnd->bd", final_weights, final_particles)

    print(f"theta_true (first 3)     : {theta_true[:3]}")
    print(f"posterior means (first 3): {posterior_means[:3]}")
    print(f"mean acceptance (batch)  : {jnp.nanmean(infos.move_acceptance):.3f}")
    print(f"posterior means (first 3): {posterior_means[:3]}")
    print(f"mean acceptance (batch)  : {jnp.nanmean(infos.move_acceptance):.3f}")
