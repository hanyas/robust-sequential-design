"""
Score-climbing policy optimization for the linear pendulum BA-MDP.

Trains a recurrent Gaussian policy to maximise the robust sequential
information gain (Sibson's alpha-mutual information) using nested SMC
over the belief-augmented MDP. After training, the learned policy mean
is evaluated on the true system with a fixed true theta.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from distrax import Block
from flax.linen.initializers import constant
from flax.training.train_state import TrainState
from jax import random

from rsed.bamdp.optimization import score_climbing
from rsed.inference.mala import create_mala_kernel
from rsed.inference.utils import systematic_resampling
from rsed.models.linear import create_linear_bamdp, create_linear_mdp, create_linear_ssm
from rsed.policies.arch import GaussDecoder, HistoryEncoder
from rsed.policies.bijector import Tanh
from rsed.policies.recurrent import create_gauss_recurrent_policy
from rsed.utils import append_tree

# ============================================================
# Experiment and environment
# ============================================================

ALPHA = 0.1
TRUE_THETA = jnp.array([14.7, 0.0, 3.0])
ESS_THRESHOLD = 0.75

ssm = create_linear_ssm(horizon=50)
kernel = create_mala_kernel(
    step_size=0.05,
    num_moves=3,
)
env = create_linear_bamdp(
    alpha=ALPHA,
    horizon=ssm.horizon,
    prior=ssm.prior,
    likelihood=ssm.likelihood,
    kernel=kernel,
    resample_fn=systematic_resampling,
    ess_threshold=ESS_THRESHOLD,
)
mdp = create_linear_mdp(theta=TRUE_THETA, horizon=ssm.horizon)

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
    NUM_HISTORY_PARTICLES = 256
    NUM_BELIEF_PARTICLES = 128
    SLEW_RATE = 0.05
    TEMPERING = 1.0

    NUM_EPOCHS = 50
    BATCH_SIZE = 64
    ADAM_LR = 1e-3

    rng_key = random.PRNGKey(42)

    rng_key, sub_key = random.split(rng_key)
    params = policy.init(
        rng_key=sub_key,
        obs_dim=env.obs_dim,
        design_dim=env.design_dim,
        batch_size=BATCH_SIZE,
    )

    learner = TrainState.create(
        params=params,
        apply_fn=lambda *_: None,
        tx=optax.adam(ADAM_LR),
    )

    def callback(epoch, avg_reward):
        print(f"Epoch {epoch + 1:3d} | avg_reward={float(avg_reward):.4f}")

    rng_key, sub_key = random.split(rng_key)
    learner = score_climbing(
        rng_key=sub_key,
        num_epochs=NUM_EPOCHS,
        env=env,
        num_history_particles=NUM_HISTORY_PARTICLES,
        num_belief_particles=NUM_BELIEF_PARTICLES,
        batch_size=BATCH_SIZE,
        alpha=ALPHA,
        policy=policy,
        learner=learner,
        tempering=TEMPERING,
        slew_rate=SLEW_RATE,
        ess_threshold=ESS_THRESHOLD,
        callback=callback,
    )

    print("\nTraining complete.")

    # --- simulate the learned policy on the true system ---
    NUM_ROLLOUTS = 16
    rng_key, sub_key = random.split(rng_key)
    rollout_keys = random.split(sub_key, NUM_ROLLOUTS)
    all_obs, all_designs = jax.vmap(simulate_policy, in_axes=(0, None, None, None, None, None))(
        rollout_keys, learner.params, policy, mdp.dynamics_fn, mdp.init_obs, mdp.horizon
    )
    plot_trajectories(all_obs, all_designs)


def simulate_policy(rng_key, params, policy, dynamics_fn, init_obs, horizon):
    """Roll out a single trajectory on the true system using the policy mean."""

    def step(carry, rng_key_t):
        obs, policy_carry, prev_design = carry
        design = policy.mean(params, policy_carry, obs, prev_design)
        next_carry, _, _ = policy.sample(rng_key_t, params, policy_carry, obs, prev_design)
        next_obs = jax.vmap(dynamics_fn, in_axes=(None, 0, 0))(rng_key_t, obs, design)
        return (next_obs, next_carry, design), (obs, design)

    init_carry = policy.reset(1)
    init_design = jnp.zeros((1, policy.dim))

    keys = random.split(rng_key, horizon)
    (final_obs, _, _), (all_obs, all_designs) = jax.lax.scan(
        f=step,
        init=(init_obs[None], init_carry, init_design),
        xs=keys,
    )
    observations = append_tree(all_obs, final_obs)  # (T+1, 1, obs_dim)
    return observations[:, 0], all_designs[:, 0]  # (T+1, obs_dim), (T, design_dim)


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
    fig.suptitle(f"BA-MDP policy on true system (alpha={ALPHA}, theta={TRUE_THETA})", fontsize=10)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
