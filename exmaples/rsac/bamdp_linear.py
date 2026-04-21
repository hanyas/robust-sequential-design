"""
Risk-sensitive soft actor-critic for the linear BA-MDP.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax.linen.initializers import constant
from jax import random

from rsed.bamdp.sac import rsac_train
from rsed.critic.recurrent import create_q_critic
from rsed.envs import create_linear_bamdp, create_linear_mdp, create_linear_ssm
from rsed.inference.mala import create_mala_kernel
from rsed.policy.arch import MLP, GaussDecoder, HistoryEncoder
from rsed.policy.bijector import Tanh
from rsed.policy.recurrent import create_gauss_recurrent_policy
from rsed.utils import append_tree

# ============================================================
# Experiment and environment
# ============================================================

ALPHA = 0.95
TRUE_THETA = jnp.array([14.7, 0.0, 3.0])
ESS_THRESHOLD = 0.75

LOG_STD_MAX = 2.0
LOG_STD_MIN = -5.0

ssm = create_linear_ssm(num_time_steps=50)
kernel = create_mala_kernel(
    step_size=0.05,
    num_moves=3,
)
env = create_linear_bamdp(
    kernel=kernel,
    alpha=ALPHA,
    num_time_steps=ssm.num_time_steps,
    ess_threshold=ESS_THRESHOLD,
)
mdp = create_linear_mdp(theta=TRUE_THETA, num_time_steps=ssm.num_time_steps)

# ============================================================
# Policy architecture
# ============================================================

bijector = Block(Tanh(), ndims=1)

encoder = HistoryEncoder(
    feature_fn=lambda x: x,
    hidden_sizes=(256, 256),
    cell_sizes=(64, 64),
)

decoder = GaussDecoder(
    hidden_sizes=(256, 256),
    output_dim=env.design_dim,
    init_log_std=constant(jnp.log(1.0)),
    min_log_std=LOG_STD_MIN,
    max_log_std=LOG_STD_MAX,
)

policy = create_gauss_recurrent_policy(
    encoder=encoder,
    decoder=decoder,
    bijector=bijector,
)

# ============================================================
# Twin-Q critics (separate encoders, no weight sharing)
# ============================================================

q1_encoder = HistoryEncoder(
    feature_fn=lambda x: x,
    hidden_sizes=(256, 256),
    cell_sizes=(64, 64),
)
q2_encoder = HistoryEncoder(
    feature_fn=lambda x: x,
    hidden_sizes=(256, 256),
    cell_sizes=(64, 64),
)

q1_critic = create_q_critic(encoder=q1_encoder, decoder=MLP(hidden_sizes=(256, 256), output_dim=1))
q2_critic = create_q_critic(encoder=q2_encoder, decoder=MLP(hidden_sizes=(256, 256), output_dim=1))

# ============================================================
# Training
# ============================================================


def main():
    NUM_BELIEF_PARTICLES = 32

    NUM_EPOCHS = 15

    EPISODES_PER_EPOCH = 32
    REPLAY_BUFFER_SIZE = int(10 * 1024)

    BATCH_SIZE = 64
    NUM_GRADIENT_STEPS = 16
    NUM_ACTION_SAMPLES = 16

    ACTOR_LR = 3e-4
    CRITIC_LR = 1e-3
    TAU = 0.005

    rng_key = random.PRNGKey(42)

    def callback(epoch, metrics):
        if metrics:
            print(
                f"Epoch {epoch + 1:3d} | "
                f"Q1={float(metrics['q1_loss']):.4f}  "
                f"Q2={float(metrics['q2_loss']):.4f}  "
                f"Actor={float(metrics['actor_loss']):.4f}  "
                f"R={float(metrics['avg_reward']):.4f}"
            )
        else:
            print(f"Epoch {epoch + 1:3d} | filling buffer...")

    rng_key, sub_key = random.split(rng_key)
    state = rsac_train(
        rng_key=sub_key,
        env=env,
        policy=policy,
        q1_critic=q1_critic,
        q2_critic=q2_critic,
        alpha=ALPHA,
        num_epochs=NUM_EPOCHS,
        episodes_per_epoch=EPISODES_PER_EPOCH,
        num_belief_particles=NUM_BELIEF_PARTICLES,
        replay_buffer_size=REPLAY_BUFFER_SIZE,
        batch_size=BATCH_SIZE,
        num_gradient_steps=NUM_GRADIENT_STEPS,
        num_action_samples=NUM_ACTION_SAMPLES,
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        tau=TAU,
        callback=callback,
    )

    print("\nTraining complete.")

    # --- simulate the learned policy on the true system ---
    NUM_ROLLOUTS = 16
    rng_key, sub_key = random.split(rng_key)
    rollout_keys = random.split(sub_key, NUM_ROLLOUTS)
    all_obs, all_designs = jax.vmap(simulate_policy, in_axes=(0, None, None, None, None, None))(
        rollout_keys, state.actor.params, policy, mdp.dynamics_fn, mdp.init_obs, mdp.num_time_steps
    )
    plot_trajectories(all_obs, all_designs)


def simulate_policy(rng_key, params, policy, dynamics_fn, init_obs, num_time_steps):
    """Roll out a single trajectory on the true system using the policy mean."""

    def step(carry, rng_key_t):
        obs, policy_carry, prev_design = carry
        next_carry, design = policy.mean(params, policy_carry, obs, prev_design)
        next_obs = dynamics_fn(rng_key_t, obs, design)
        return (next_obs, next_carry, design), (obs, design)

    init_carry = policy.reset(1)
    init_design = jnp.zeros(policy.dim)

    keys = random.split(rng_key, num_time_steps)
    (last_obs, _, _), (all_obs, all_designs) = jax.lax.scan(
        f=step,
        init=(init_obs, init_carry, init_design),
        xs=keys,
    )
    all_observations = append_tree(all_obs, last_obs)
    return all_observations, all_designs


def plot_trajectories(all_observations, all_designs):
    """Plot a batch of trajectories on shared axes."""
    obs_dim = all_observations.shape[2]
    design_dim = all_designs.shape[2]
    n_rows = obs_dim + design_dim

    fig, axes = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]

    for i in range(obs_dim):
        axes[i].plot(all_observations[:, :, i].T, color="steelblue", alpha=0.4, lw=1)
        axes[i].set_ylabel(f"state[{i}]")
        axes[i].grid(True)

    for i in range(design_dim):
        axes[obs_dim + i].plot(all_designs[:, :, i].T, color="darkorange", alpha=0.4, lw=1)
        axes[obs_dim + i].set_ylabel(f"design[{i}]")
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.suptitle(f"RSAC policy on true system (alpha={ALPHA}, theta={TRUE_THETA})", fontsize=10)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
