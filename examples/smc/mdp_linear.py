"""
Score-climbing control of the linear MDP.
"""

import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from rsed.envs import create_linear_mdp
from rsed.mdp.smc import score_climbing
from rsed.policy import GaussDecoder, HistoryEncoder, RecurrentGaussPolicy, Tanh
from rsed.utils import policy_evaluation_for_mdp

TRUE_THETA = jnp.array([14.7, 0.0, 3.0])


def plot_trajectories(observations, designs):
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
    fig.suptitle(f"MDP score-climbing policy", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=100)
    p.add_argument("--num-particles", type=int, default=256)
    p.add_argument("--num-rollouts", type=int, default=1024)

    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--ess-threshold", type=float, default=0.5)

    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--cell-sizes", type=int, nargs="+", default=(32, 32))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--init-log-std", type=float, default=0.0)

    p.add_argument("--num-epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)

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

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch, _):
        returns, _, _ = policy_evaluation_for_mdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            init_obs=mdp.init_obs,
            dynamics_fn=mdp.dynamics_fn,
            reward_fn=mdp.reward_fn,
            num_time_steps=mdp.num_time_steps,
            num_rollouts=args.num_rollouts,
        )
        avg_return = jnp.mean(returns)
        print(f"Epoch {epoch + 1:3d} | AvgReturn={float(avg_return):.4f}")

    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        num_time_steps=mdp.num_time_steps,
        num_particles=args.num_particles,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=mdp.reward_fn,
        policy=policy,
        temperature=args.temperature,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        ess_threshold=args.ess_threshold,
        callback=callback,
    )
    print("\nTraining complete.")

    rng_key, sub_key = random.split(rng_key)
    _, observations, designs = policy_evaluation_for_mdp(
        rng_key=sub_key,
        policy=policy,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=mdp.reward_fn,
        num_time_steps=mdp.num_time_steps,
        num_rollouts=args.num_rollouts,
    )
    plot_trajectories(observations, designs)


if __name__ == "__main__":
    main()
