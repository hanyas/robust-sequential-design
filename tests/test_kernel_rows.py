"""Filtering-time kernel-training rows must be internally consistent."""

from __future__ import annotations

from distrax import Block
from flax import nnx
import jax
from jax import random
import jax.numpy as jnp

from robayesed.bamdp import smc_for_bamdp
from robayesed.bamdp.policy_gradient import flatten_kernel_rows
from robayesed.envs import create_pendulum_bamdp
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import log_path_likelihood
from robayesed.inference import make_cov_proposal
from robayesed.policy import GaussDecoder
from robayesed.policy import GaussRecurrentPolicy
from robayesed.policy import RecurrentEncoder
from robayesed.policy import Tanh


def test_kernel_rows_match_belief_cumulative_loglik() -> None:
    num_time_steps = 5
    num_history_particles = 8
    num_belief_particles = 16
    alpha = 0.5

    env = create_pendulum_bamdp(
        kernel=create_random_walk_kernel(proposal_fn=make_cov_proposal(), num_moves=2),
        num_particles=num_belief_particles,
    )
    likelihood = env.dynamics.likelihood

    rngs = nnx.Rngs(0)
    policy = GaussRecurrentPolicy(
        encoder=RecurrentEncoder(
            obs_dim=env.obs_dim,
            design_dim=env.design_dim,
            hidden_dim=(16,),
            cell_dim=(8,),
            rngs=rngs,
        ),
        decoder=GaussDecoder(
            input_dim=8,
            hidden_dim=(16,),
            output_dim=env.design_dim,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )

    history, beliefs, _, history_info, _ = smc_for_bamdp(
        rng_key=random.PRNGKey(1),
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_particles=num_history_particles,
        ess_threshold=0.9,
    )
    assert bool(jnp.any(history_info.resampled)), "outer resampling never fired; replay untested"

    particles, weights, observations, designs, masks = flatten_kernel_rows(
        history=history,
        beliefs=beliefs,
    )

    flat_size = num_time_steps * num_history_particles
    flat_time = jnp.repeat(jnp.arange(1, num_time_steps + 1, dtype=jnp.int32), num_history_particles)
    assert particles.shape == (flat_size, num_belief_particles, env.param_dim)
    assert weights.shape == (flat_size, num_belief_particles)
    assert jnp.allclose(jnp.sum(masks, axis=-1), flat_time.astype(masks.dtype))

    def row_loglik(theta, obs_row, design_row, time_index):
        return log_path_likelihood(
            likelihood=likelihood,
            theta=theta,
            observations=obs_row,
            designs=design_row,
            time_index=time_index,
        )

    recomputed = jax.vmap(lambda th, o, d, t: jax.vmap(lambda x: row_loglik(x, o, d, t))(th))(
        particles, observations, designs, flat_time
    )

    flat_cumulative_loglik = beliefs.cumulative_loglik[1:].reshape(flat_size, num_belief_particles)
    assert jnp.allclose(recomputed, flat_cumulative_loglik, atol=1e-3), (
        "reconstructed prefixes disagree with the clouds' cumulative "
        "log-likelihoods; cache replay and belief lineage are misaligned"
    )
