"""
Score-climbing policy optimization for the linear pendulum BA-MDP
using a belief-conditioned (set-transformer) policy.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from distrax import Block
from flax.linen.initializers import constant
from flax.training.train_state import TrainState
from jax import Array, random

from rsed.bamdp.smc import score_climbing
from rsed.inference.mala import create_mala_kernel
from rsed.inference.utils import systematic_resampling
from rsed.models.linear import create_linear_bamdp, create_linear_mdp, create_linear_ssm
from rsed.policies.arch import AttentionBeliefEncoder, BeliefEncoder, GaussDecoder
from rsed.policies.bijector import Tanh
from rsed.policies.belief import create_gauss_belief_policy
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

# encoder = BeliefEncoder(
#     feature_fn=lambda x: x,
#     hidden_dim=64,
#     num_heads=4,
#     num_seeds=1,
#     num_blocks=2,
#     mlp_hidden=(128, 128),
#     output_dim=64,
# )


encoder = AttentionBeliefEncoder(
    feature_fn=lambda x: x,
    hidden_size=128,
    attention_size=128,
    num_heads=8,
    output_dim=128,
)

decoder = GaussDecoder(
    hidden_sizes=(256, 256),
    output_dim=env.design_dim,
    init_log_std=constant(jnp.log(3.0)),
)

policy = create_gauss_belief_policy(
    encoder=encoder,
    decoder=decoder,
    bijector=bijector,
    alpha=ALPHA,
)


# ============================================================
# Training
# ============================================================


def main():
    NUM_HISTORY_PARTICLES = 256
    NUM_BELIEF_PARTICLES = 32
    SLEW_RATE = 0.0
    TEMPERING = 1.0

    NUM_EPOCHS = 25
    BATCH_SIZE = 32
    ADAM_LR = 3e-4

    rng_key = random.PRNGKey(42)

    # Initialise policy params with a dummy belief
    rng_key, init_key, belief_key = random.split(rng_key, 3)
    dummy_belief = env.init_belief(belief_key, NUM_BELIEF_PARTICLES)
    params = policy.init(rng_key=init_key, belief=dummy_belief, observation=env.init_obs)

    learner = TrainState.create(
        params=params,
        apply_fn=lambda *_: None,
        tx=optax.adam(ADAM_LR),
    )

    def callback(epoch, avg_reward):
        print(f"Epoch {epoch + 1:3d} | Reward={float(avg_reward):.4f}")

    rng_key, sub_key = random.split(rng_key)
    learner = score_climbing(
        rng_key=sub_key,
        horizon=env.horizon,
        num_history_particles=NUM_HISTORY_PARTICLES,
        num_belief_particles=NUM_BELIEF_PARTICLES,
        init_obs=env.init_obs,
        dynamics_fn=env.dynamics_fn,
        policy=policy,
        learner=learner,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        init_belief=env.init_belief,
        update_belief=env.update_belief,
        reward_fn=env.reward_fn,
        slew_rate=SLEW_RATE,
        tempering=TEMPERING,
        ess_threshold=ESS_THRESHOLD,
        callback=callback,
    )

    print("\nTraining complete.")

    # --- simulate the learned policy on the true system ---
    NUM_ROLLOUTS = 16
    rng_key, sub_key = random.split(rng_key)
    rollout_keys = random.split(sub_key, NUM_ROLLOUTS)
    all_obs, all_designs = jax.vmap(simulate_policy, in_axes=(0, None, None, None, None, None, None, None))(
        rollout_keys,
        learner.params,
        policy,
        mdp.dynamics_fn,
        mdp.init_obs,
        mdp.horizon,
        env.init_belief,
        env.update_belief,
    )
    plot_trajectories(all_obs, all_designs)


def simulate_policy(rng_key, params, policy, dynamics_fn, init_obs, horizon, init_belief, update_belief):
    """Roll out a single trajectory on the true system using the belief policy mean."""
    NUM_BELIEF_PARTICLES = 128

    obs_dim = init_obs.shape[-1]
    design_dim = policy.dim

    # Pre-allocate observation and design caches for belief updates
    obs_cache = jnp.zeros((horizon + 1, obs_dim))
    obs_cache = obs_cache.at[0].set(init_obs)
    design_cache = jnp.zeros((horizon, design_dim))

    rng_key, sub_key = random.split(rng_key)
    belief = init_belief(sub_key, NUM_BELIEF_PARTICLES)

    def step(carry, rng_key_t):
        obs, belief, obs_cache, design_cache, t = carry

        # Get design from belief policy
        design = policy.mean(params, belief, obs)

        # Update caches
        design_cache = design_cache.at[t].set(design)

        # Step the true dynamics
        next_obs = dynamics_fn(rng_key_t, obs, design)

        # Update observation cache
        obs_cache = obs_cache.at[t + 1].set(next_obs)

        # Update belief with new observation
        rng_key_belief, _ = random.split(rng_key_t)
        next_belief = update_belief(rng_key_belief, belief, obs_cache, design_cache, t + 1)

        return (next_obs, next_belief, obs_cache, design_cache, t + 1), (obs, design)

    keys = random.split(rng_key, horizon)
    (last_obs, _, _, _, _), (all_obs, all_designs) = jax.lax.scan(
        f=step,
        init=(init_obs, belief, obs_cache, design_cache, 0),
        xs=keys,
    )
    all_observations = jnp.concatenate([all_obs, last_obs[None]], axis=0)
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
    fig.suptitle(f"BA-MDP belief policy on true system (alpha={ALPHA}, theta={TRUE_THETA})", fontsize=10)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
