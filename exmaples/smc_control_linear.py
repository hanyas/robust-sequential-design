"""
Score-climbing control of the linear pendulum.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from distrax import Block
from flax.linen.initializers import constant
from flax.training.train_state import TrainState
from jax import random

from rsed.control.score_climbing import score_climbing
from rsed.models.linear import create_linear_mdp
from rsed.policies.arch import GaussDecoder, HistoryEncoder
from rsed.policies.bijector import Tanh
from rsed.policies.recurrent import create_gauss_recurrent_policy
from rsed.utils import append_tree

# ============================================================
# MDP environment
# ============================================================

TRUE_THETA = jnp.array([14.7, 0.0, 3.0])
mdp = create_linear_mdp(theta=TRUE_THETA, horizon=100)

# ============================================================
# Policy architecture
# ============================================================

bijector = Block(Tanh(), ndims=1)

encoder = HistoryEncoder(
    feature_fn=lambda x: x,
    hidden_sizes=(256, 256),
    cell_sizes=(32,),
)

decoder = GaussDecoder(
    hidden_sizes=(256, 256),
    output_dim=mdp.design_dim,
    init_log_std=constant(jnp.log(1.0)),
)

policy = create_gauss_recurrent_policy(
    encoder=encoder,
    decoder=decoder,
    bijector=bijector,
)


# ============================================================
# Training
# ============================================================


def main():
    NUM_EPOCHS = 50
    BATCH_SIZE = 32
    NUM_PARTICLES = 256
    TEMPERING = 0.1
    ESS_THRESHOLD = 0.75
    ADAM_LR = 1e-3

    rng_key = random.PRNGKey(42)

    rng_key, sub_key = random.split(rng_key, 2)
    params = policy.init(
        rng_key=sub_key,
        obs_dim=mdp.obs_dim,
        design_dim=mdp.design_dim,
        batch_size=BATCH_SIZE,
    )

    learner = TrainState.create(
        params=params,
        apply_fn=lambda *_: None,
        tx=optax.adam(ADAM_LR),
    )

    def callback(epoch, avg_reward):
        print(f"Epoch {epoch + 1:3d} | " f"avg_reward={float(avg_reward):.2f}")

    rng_key, sub_key = random.split(rng_key, 2)
    learner = score_climbing(
        rng_key=sub_key,
        num_epochs=NUM_EPOCHS,
        horizon=mdp.horizon,
        num_particles=NUM_PARTICLES,
        batch_size=BATCH_SIZE,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=mdp.reward_fn,
        policy=policy,
        learner=learner,
        tempering=TEMPERING,
        ess_threshold=ESS_THRESHOLD,
        callback=callback,
    )

    print("\nTraining complete.")

    # --- simulate a batch of trajectories and plot ---
    NUM_ROLLOUTS = 16
    rng_key, sub_key = random.split(rng_key)
    rollout_keys = random.split(sub_key, NUM_ROLLOUTS)
    all_obs, all_designs = jax.vmap(simulate_policy, in_axes=(0, None, None, None, None, None))(
        rollout_keys, learner.params, policy, mdp.dynamics_fn, mdp.init_obs, mdp.horizon
    )
    plot_trajectories(all_obs, all_designs)


def simulate_policy(rng_key, params, policy, dynamics_fn, init_obs, horizon):
    """Roll out a single trajectory using the policy mean."""

    def step(carry, rng_key_t):
        obs, policy_carry, prev_design = carry
        design = policy.mean(params, policy_carry, obs, prev_design)
        next_carry, _, _ = policy.sample(rng_key_t, params, policy_carry, obs, prev_design)
        next_obs = jax.vmap(dynamics_fn, in_axes=(None, 0, 0))(rng_key_t, obs, design)
        return (next_obs, next_carry, design), (obs, design)

    init_carry = policy.reset(1)
    init_design = jnp.zeros((1, policy.dim))
    init_obs = jnp.expand_dims(init_obs, axis=0)

    keys = random.split(rng_key, horizon)
    (final_obs, _, _), (all_obs, all_designs) = jax.lax.scan(
        f=step,
        init=(init_obs, init_carry, init_design),
        xs=keys,
    )
    all_observations = append_tree(all_obs, final_obs)
    return all_observations, all_designs


def plot_trajectories(all_observations, all_designs):
    """Plot a batch of trajectories on shared axes."""
    obs_dim = all_observations.shape[2]
    design_dim = all_designs.shape[2]
    n_rows = obs_dim + design_dim

    fig, axes = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]

    # all_observations: (B, T+1, obs_dim) -> transpose to (T+1, B) per dim
    for i in range(obs_dim):
        axes[i].plot(all_observations[:, :, i].T, color="steelblue", alpha=0.4, lw=1)
        axes[i].set_ylabel(f"state[{i}]")
        axes[i].grid(True)

    for i in range(design_dim):
        axes[obs_dim + i].plot(all_designs[:, :, i].T, color="darkorange", alpha=0.4, lw=1)
        axes[obs_dim + i].set_ylabel(f"action[{i}]")
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
