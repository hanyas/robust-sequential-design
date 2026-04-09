"""
Score-climbing control of the linear pendulum.

Trains a recurrent Gaussian policy to swing up a pendulum from (0,0)
to (pi,0) using SMC-based trajectory optimisation.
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
    num_cells=(32,),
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

    # --- simulate mean policy ---
    rng_key, sub_key = random.split(rng_key)
    observations, designs = simulate_policy(
        rng_key=sub_key,
        params=learner.params,
        policy=policy,
        dynamics_fn=mdp.dynamics_fn,
        init_obs=mdp.init_obs,
        horizon=mdp.horizon,
    )
    plot_trajectory(observations, designs)


def simulate_policy(rng_key, params, policy, dynamics_fn, init_obs, horizon):
    """Roll out the policy mean on the stochastic dynamics."""

    def step(carry, rng_key_t):
        obs, policy_carry, prev_design = carry
        # policy expects (1, dim) inputs
        obs_b = obs[None]
        prev_design_b = prev_design[None]
        design_b = policy.mean(params, policy_carry, obs_b, prev_design_b)
        next_carry, _, _ = policy.sample(
            rng_key_t, params, policy_carry, obs_b, prev_design_b
        )
        design = design_b[0]
        next_obs = dynamics_fn(rng_key_t, obs, design)
        return (next_obs, next_carry, design), (obs, design)

    init_carry = policy.reset(1)
    init_design = jnp.zeros((policy.dim,))

    keys = random.split(rng_key, horizon)
    (final_obs, _, _), (all_obs, all_designs) = jax.lax.scan(
        step,
        (init_obs, init_carry, init_design),
        keys,
    )
    observations = jnp.concatenate([all_obs, final_obs[None]], axis=0)  # (T+1, obs_dim)
    return observations, all_designs  # (T+1, obs_dim), (T, design_dim)


def plot_trajectory(observations, designs):
    """Plot state and action trajectories."""
    T = designs.shape[0]
    t_obs = jnp.arange(T + 1)
    t_act = jnp.arange(T)

    obs_dim = observations.shape[-1]
    design_dim = designs.shape[-1]
    n_rows = obs_dim + design_dim

    fig, axes = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]

    state_labels = [f"state[{i}]" for i in range(obs_dim)]
    action_labels = [f"action[{i}]" for i in range(design_dim)]

    for i, label in enumerate(state_labels):
        axes[i].plot(t_obs, observations[:, i])
        axes[i].set_ylabel(label)
        axes[i].grid(True)

    for i, label in enumerate(action_labels):
        axes[obs_dim + i].plot(t_act, designs[:, i])
        axes[obs_dim + i].set_ylabel(label)
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.tight_layout()
    plt.savefig("trajectory.png", dpi=150)
    print("Trajectory saved to trajectory.png")


if __name__ == "__main__":
    main()
