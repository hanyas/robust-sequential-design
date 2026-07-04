"""
Score-climbing history-based policy for the linear BA-MDP.
"""

import argparse

from distrax import Block
from flax import nnx
import jax
from jax import random
import jax.numpy as jnp
import matplotlib.pyplot as plt

from rsed.bamdp import score_climbing
from rsed.bamdp import smc_for_bamdp
from rsed.envs import create_pendulum_bamdp
from rsed.inference.rwmh import create_random_walk_kernel
from rsed.inference.rwmh import make_cov_proposal
from rsed.policy import GaussDecoder
from rsed.policy import GruHistoryEncoder
from rsed.policy import MultiHeadGaussDecoder
from rsed.policy import RecurrentHistoryGaussPolicy
from rsed.policy import Tanh

# jax.config.update("jax_enable_x64", True)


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
    fig.suptitle(f"BA-MDP history policy on true system", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-time-steps", type=int, default=50)
    p.add_argument("--num-history-particles", type=int, default=256)
    p.add_argument("--num-belief-particles", type=int, default=128)

    p.add_argument("--alpha", type=float, default=1.65)
    p.add_argument("--slew-rate", type=float, default=0.01)

    p.add_argument("--rwmh-scale", type=float, default=1.0)
    p.add_argument("--rwmh-num-moves", type=int, default=3)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--policy-encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-encoder-cells", type=int, nargs="+", default=(64, 64))
    p.add_argument("--policy-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-init-log-std", type=float, default=0.0)
    p.add_argument("--policy-min-log-std", type=float, default=-5.0)
    p.add_argument("--policy-max-log-std", type=float, default=2.0)

    p.add_argument("--num-epochs", type=int, default=100)
    p.add_argument("--policy-batch-size", type=int, default=64)
    p.add_argument("--policy-learning-rate", type=float, default=1e-3)

    p.add_argument("--num-eval-episodes", type=int, default=1024)

    args = p.parse_args()

    kernel = create_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=args.rwmh_scale),
        num_moves=args.rwmh_num_moves,
    )
    env = create_pendulum_bamdp(
        kernel=kernel,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    rngs = nnx.Rngs(args.seed)
    encoder = GruHistoryEncoder(
        obs_dim=env.obs_dim,
        design_dim=env.design_dim,
        hidden_dim=args.policy_encoder_hidden,
        cell_dim=args.policy_encoder_cells,
        rngs=rngs,
    )
    # decoder = GaussDecoder(
    #     input_dim=args.policy_encoder_cells[-1],
    #     hidden_dim=args.policy_head_hidden,
    #     output_dim=env.design_dim,
    #     init_log_std=args.policy_init_log_std,
    #     min_log_std=args.policy_min_log_std,
    #     max_log_std=args.policy_max_log_std,
    #     rngs=rngs,
    # )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.policy_encoder_cells[-1],
        hidden_dim=args.policy_head_hidden,
        output_dim=env.design_dim,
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

    def callback(epoch, diagnostics=None):
        history, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            alpha=args.alpha,
            slew_rate=0.0,
            num_time_steps=env.num_time_steps,
            num_particles=args.num_eval_episodes,
            ess_threshold=0.0,
            stochastic=False,
        )
        risk_param = (args.alpha - 1.0) / args.alpha
        J_alpha = log_evidence / risk_param
        returns = jnp.sum(history.rewards, axis=0)
        base_entropy = policy.entropy()

        if diagnostics is None:
            move_acceptance = float("nan")
        else:
            move_acceptance = float(jnp.nanmean(diagnostics["belief_info"].move_acceptance))
        print(
            f"Epoch {epoch:3d} | J_alpha={float(J_alpha):.4f} | "
            f"mean_R={float(jnp.mean(returns)):.3f} | "
            f"min_R={float(jnp.min(returns)):.3f} | "
            f"max_R={float(jnp.max(returns)):.3f} | "
            f"base_H={float(base_entropy):.3f} | "
            f"move_accept={move_acceptance:.3f}"
        )

    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=args.alpha,
        slew_rate=args.slew_rate,
        num_time_steps=env.num_time_steps,
        num_particles=args.num_history_particles,
        ess_threshold=args.ess_threshold,
        num_epochs=args.num_epochs,
        policy_batch_size=args.policy_batch_size,
        policy_learning_rate=args.policy_learning_rate,
        callback=callback,
    )
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
