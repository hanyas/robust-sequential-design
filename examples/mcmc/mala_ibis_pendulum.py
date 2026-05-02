"""
IBIS on the pendulum model.
"""

from __future__ import annotations

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.envs import create_pendulum_ssm
from rsed.inference import effective_sample_size
from rsed.inference import prepend_tree
from rsed.inference import systematic_resampling
from rsed.inference.belief import initialize_smc_belief
from rsed.inference.belief import resample_smc_belief
from rsed.inference.belief import update_smc_belief
from rsed.inference.mala import create_mala_kernel
from rsed.types import BeliefInfo
from rsed.policy import RecurrentHistoryUniformPolicy
from rsed.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import PRNGKey
from rsed.types import SMCBelief


def generate_trajectory(
    rng_key: PRNGKey,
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

    step_keys = random.split(scan_key, num_time_steps)
    _, (designs, observations) = jax.lax.scan(
        f=step,
        init=(init_obs, init_design),
        xs=step_keys,
    )

    return theta_true, observations, designs


def run_ibis(
    rng_key: PRNGKey,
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
) -> tuple[SMCBelief, BeliefInfo]:
    """Run IBIS. Returns stacked (beliefs, infos) over all num_time_steps steps."""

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
            )

        def false_fn(current_belief: SMCBelief) -> tuple[SMCBelief, Array]:
            return current_belief, jnp.nan

        belief, move_acceptance = jax.lax.cond(
            pred=should_move,
            true_fun=true_fn,
            false_fun=false_fn,
            operand=belief,
        )
        info = BeliefInfo(
            ess=ess,
            resampled=should_move,
            move_acceptance=move_acceptance,
        )
        return belief, (belief, info)

    prev_observations = all_observations[:-1]

    rng_key, init_key, scan_key = random.split(rng_key, 3)
    init_belief = initialize_smc_belief(init_key, prior, num_particles)

    step_keys = random.split(scan_key, num_time_steps)
    time_indices = jnp.arange(num_time_steps, dtype=jnp.int32) + 1

    _, (belief_history, info_history) = jax.lax.scan(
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

    return prepend_tree(init_belief, belief_history), info_history


if __name__ == "__main__":
    ssm = create_pendulum_ssm()

    prior = ssm.prior
    likelihood = ssm.likelihood
    init_obs = likelihood.init(random.PRNGKey(0))
    num_time_steps = ssm.num_time_steps

    policy = RecurrentHistoryUniformPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )

    kernel = create_mala_kernel(
        step_size=0.05,
        num_moves=5,
    )

    rng_key = random.PRNGKey(0)
    rng_key, traj_key, ibis_key = random.split(rng_key, 3)

    theta_true, observations, designs = generate_trajectory(
        rng_key=traj_key,
        prior=prior,
        likelihood=likelihood,
        policy=policy,
        init_obs=init_obs,
        num_time_steps=num_time_steps,
    )
    print(f"theta_true      : {theta_true}")
    print(f"observations    : {observations.shape}")
    print(f"designs         : {designs.shape}")

    beliefs, infos = run_ibis(
        rng_key=ibis_key,
        alpha=0.75,
        prior=prior,
        likelihood=likelihood,
        kernel=kernel,
        observations=observations,
        designs=designs,
        init_obs=init_obs,
        num_time_steps=num_time_steps,
        num_particles=256,
    )

    final = jax.tree.map(lambda x: x[-1], beliefs)
    posterior_mean = jnp.sum(final.weights[:, None] * final.particles, axis=0)
    print(f"\nposterior mean  : {posterior_mean}")
    print(f"mean acceptance : {jnp.nanmean(infos.move_acceptance):.3f}")
