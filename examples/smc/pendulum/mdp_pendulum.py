"""
Score-climbing control of the linear MDP.
"""

import argparse

from distrax import Block
from flax import nnx
from jax import random
import jax.numpy as jnp
import matplotlib.pyplot as plt

from rsed.envs import create_pendulum_mdp
from rsed.mdp import score_climbing
from rsed.mdp import smc_for_mdp
from rsed.policy import GaussDecoder
from rsed.policy import GruHistoryEncoder
from rsed.policy import MultiHeadGaussDecoder
from rsed.policy import RecurrentHistoryGaussPolicy
from rsed.policy import Tanh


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

    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--ess-threshold", type=float, default=0.5)

    p.add_argument("--policy-encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-encoder-cells", type=int, nargs="+", default=(32, 32))
    p.add_argument("--policy-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-init-log-std", type=float, default=0.0)
    p.add_argument("--policy-min-log-std", type=float, default=-5.0)
    p.add_argument("--policy-max-log-std", type=float, default=2.0)

    p.add_argument("--num-epochs", type=int, default=100)
    p.add_argument("--policy-batch-size", type=int, default=32)
    p.add_argument("--policy-learning-rate", type=float, default=1e-3)

    p.add_argument("--num-eval-rollouts", type=int, default=1024)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    TRUE_THETA = jnp.array([14.7, 0.0, 3.0])
    mdp = create_pendulum_mdp(theta=TRUE_THETA, num_time_steps=args.num_time_steps)

    rngs = nnx.Rngs(args.seed)

    encoder = GruHistoryEncoder(
        obs_dim=mdp.obs_dim,
        design_dim=mdp.design_dim,
        hidden_dim=args.policy_encoder_hidden,
        cell_dim=args.policy_encoder_cells,
        rngs=rngs,
    )
    # decoder = GaussDecoder(
    #     input_dim=args.policy_encoder_cells[-1],
    #     hidden_dim=args.policy_head_hidden,
    #     output_dim=mdp.design_dim,
    #     init_log_std=args.policy_init_log_std,
    #     min_log_std=args.policy_min_log_std,
    #     max_log_std=args.policy_max_log_std,
    #     rngs=rngs,
    # )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.policy_encoder_cells[-1],
        hidden_dim=args.policy_head_hidden,
        output_dim=mdp.design_dim,
        init_log_std=args.policy_init_log_std,
        min_log_std=args.policy_min_log_std,
        max_log_std=args.policy_max_log_std,
        rngs=rngs,
    )
    policy = RecurrentHistoryGaussPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
    )

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch):
        history = smc_for_mdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            dynamics=mdp.dynamics,
            reward_fn=mdp.reward_fn,
            temperature=args.temperature,
            num_time_steps=mdp.num_time_steps,
            num_particles=args.num_eval_rollouts,
            ess_threshold=0.0,
            stochastic=False,
        )
        returns = jnp.sum(history.rewards, axis=0)
        base_entropy = policy.entropy()
        print(
            f"Epoch {epoch:3d} | "
            f"mean_R={float(jnp.mean(returns)):.3f} | "
            f"min_R={float(jnp.min(returns)):.3f} | "
            f"max_R={float(jnp.max(returns)):.3f} | "
            f"base_H={float(base_entropy):.3f}"
        )

    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        policy=policy,
        dynamics=mdp.dynamics,
        reward_fn=mdp.reward_fn,
        temperature=args.temperature,
        num_time_steps=mdp.num_time_steps,
        num_particles=args.num_particles,
        ess_threshold=args.ess_threshold,
        num_epochs=args.num_epochs,
        policy_batch_size=args.policy_batch_size,
        policy_learning_rate=args.policy_learning_rate,
        callback=callback,
    )
    print("\nTraining complete.")

    if args.no_plot:
        return

    rng_key, sub_key = random.split(rng_key)
    history = smc_for_mdp(
        rng_key=sub_key,
        policy=policy,
        dynamics=mdp.dynamics,
        reward_fn=mdp.reward_fn,
        temperature=args.temperature,
        num_time_steps=mdp.num_time_steps,
        num_particles=args.num_eval_rollouts,
        ess_threshold=0.0,
        stochastic=False,
    )
    observations = jnp.swapaxes(history.particles.observations, 0, 1)
    designs = jnp.swapaxes(history.particles.designs, 0, 1)
    plot_trajectories(observations, designs)


if __name__ == "__main__":
    main()
