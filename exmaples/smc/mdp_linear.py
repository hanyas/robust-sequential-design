"""
Score-climbing control of the linear MDP.
"""

import argparse

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from rsed.envs import create_linear_mdp
from rsed.mdp.smc import score_climbing
from rsed.policy import GaussDecoder, HistoryEncoder, RecurrentGaussPolicy, Tanh
from rsed.utils import append_tree

TRUE_THETA = jnp.array([14.7, 0.0, 3.0])


def plot_trajectories(observations, designs, temperature):
    obs_dim = observations.shape[2]
    design_dim = designs.shape[2]
    n_rows = obs_dim + design_dim

    fig, axes = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]

    for i in range(obs_dim):
        axes[i].plot(observations[:, :, i].T, color="steelblue", alpha=0.4, lw=1)
        axes[i].set_ylabel(f"state[{i}]")
        axes[i].grid(True)

    for i in range(design_dim):
        axes[obs_dim + i].plot(designs[:, :, i].T, color="darkorange", alpha=0.4, lw=1)
        axes[obs_dim + i].set_ylabel(f"design[{i}]")
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.suptitle(f"MDP score-climbing policy (temperature={temperature}, theta={TRUE_THETA})", fontsize=10)
    fig.tight_layout()
    plt.show()


def simulate_policy(rng_key, policy, init_obs, dynamics_fn, num_time_steps, num_rollouts):
    """Roll out batched trajectories using the policy mean."""

    def step(carry, rng_keys_t):
        obs, policy_carry, prev_design = carry
        next_carry, design = policy.mean(policy_carry, obs, prev_design)
        next_obs = dynamics_fn(rng_keys_t, obs, design)
        return (next_obs, next_carry, design), (obs, design)

    init_carry = policy.reset(num_rollouts)
    init_design = jnp.zeros((num_rollouts, policy.dim))
    init_obs = jnp.broadcast_to(init_obs, (num_rollouts, *init_obs.shape))

    keys = random.split(rng_key, num_time_steps * num_rollouts).reshape(num_time_steps, num_rollouts, -1)
    (last_obs, _, _), (all_obs, all_designs) = jax.lax.scan(
        f=step,
        init=(init_obs, init_carry, init_design),
        xs=keys,
    )
    all_obs = append_tree(all_obs, last_obs)
    return jnp.swapaxes(all_obs, 0, 1), jnp.swapaxes(all_designs, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=100)

    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--num-epochs", type=int, default=50)
    p.add_argument("--num-particles", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)

    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--cell-sizes", type=int, nargs="+", default=(32, 32))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--init-log-std", type=float, default=0.0)

    p.add_argument("--num-rollouts", type=int, default=16)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    mdp = create_linear_mdp(theta=TRUE_THETA, num_time_steps=args.num_time_steps)
    rngs = nnx.Rngs(args.seed)

    encoder = HistoryEncoder(
        obs_dim=mdp.obs_dim,
        design_dim=mdp.design_dim,
        hidden_sizes=args.encoder_hidden,
        cell_sizes=args.cell_sizes,
        rngs=rngs,
    )
    decoder = GaussDecoder(
        in_dim=args.cell_sizes[-1],
        hidden_sizes=args.head_hidden,
        out_dim=mdp.design_dim,
        init_log_std=args.init_log_std,
        rngs=rngs,
    )
    policy = RecurrentGaussPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
    )

    def callback(epoch, avg_reward):
        print(f"Epoch {epoch + 1:3d} | Reward={float(avg_reward):.2f}")

    rng_key = random.PRNGKey(args.seed)
    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        num_epochs=args.num_epochs,
        num_time_steps=mdp.num_time_steps,
        num_particles=args.num_particles,
        batch_size=args.batch_size,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=mdp.reward_fn,
        policy=policy,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        ess_threshold=args.ess_threshold,
        callback=callback,
    )

    print("\nTraining complete.")

    if args.no_plot:
        return

    rng_key, sub_key = random.split(rng_key)
    all_obs, all_designs = simulate_policy(
        rng_key=sub_key,
        policy=policy,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        num_time_steps=mdp.num_time_steps,
        num_rollouts=args.num_rollouts,
    )
    plot_trajectories(all_obs, all_designs, args.temperature)


if __name__ == "__main__":
    main()
