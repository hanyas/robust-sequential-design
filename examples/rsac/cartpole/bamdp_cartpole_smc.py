"""
Risk-sensitive soft actor-critic on the cartpole BA-MDP.
"""

import argparse

from distrax import Block
from flax import nnx
from jax import random
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import matplotlib.pyplot as plt

from rsed.bamdp import actor_critic
from rsed.bamdp import execute_policy
from rsed.critic import QHead
from rsed.critic import create_critic_ensemble
from rsed.envs import create_cartpole_bamdp
from rsed.inference.rwmh import create_random_walk_kernel
from rsed.inference.rwmh import make_log_cov_proposal
from rsed.policy import MLP
from rsed.policy import GaussDecoder
from rsed.policy import GruHistoryEncoder
from rsed.policy import RecurrentGaussPolicy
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
    fig.suptitle("Cartpole BA-MDP RSAC policy", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=50)
    p.add_argument("--num-belief-particles", type=int, default=256)

    p.add_argument("--alpha", type=float, default=1.15)
    p.add_argument("--discount", type=float, default=0.985)
    p.add_argument("--entropy-mult", type=float, default=0.1)
    p.add_argument("--entropy-lr", type=float, default=0.0)
    p.add_argument("--entropy-decay", type=float, default=0.0)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--rwmh-scale", type=float, default=1.0)
    p.add_argument("--rwmh-num-moves", type=int, default=3)

    p.add_argument("--num-epochs", type=int, default=25)
    p.add_argument("--num-sim-envs", type=int, default=32)
    p.add_argument("--num-steps-per-epoch", type=int, default=128)
    p.add_argument("--num-design-samples", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-buffer-size", type=int, default=10_000)
    p.add_argument("--min-buffer-size", type=int, default=1000)

    p.add_argument("--policy-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--polyak-lr", type=float, default=0.001)
    p.add_argument("--window-length", type=int, default=50)
    p.add_argument("--burn-in-length", type=int, default=0)

    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--encoder-cells", type=int, nargs="+", default=(64, 64))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--init-log-std", type=float, default=0.0)
    p.add_argument("--num-heads", type=int, default=2)

    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--num-eval-episodes", type=int, default=1024)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    kernel = create_random_walk_kernel(
        proposal_fn=make_log_cov_proposal(scale=args.rwmh_scale),
        num_moves=args.rwmh_num_moves,
    )
    env = create_cartpole_bamdp(
        kernel=kernel,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    rngs = nnx.Rngs(args.seed)

    def make_encoder(rngs):
        return GruHistoryEncoder(
            obs_dim=env.obs_dim,
            design_dim=env.design_dim,
            hidden_dim=args.encoder_hidden,
            cell_dim=args.encoder_cells,
            rngs=rngs,
        )

    def make_head(rngs):
        return QHead(
            decoder=MLP(
                input_dim=args.encoder_cells[-1] + env.design_dim,
                hidden_dim=args.head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        )

    policy = RecurrentGaussPolicy(
        encoder=make_encoder(rngs),
        decoder=GaussDecoder(
            input_dim=args.encoder_cells[-1],
            hidden_dim=args.head_hidden,
            output_dim=env.design_dim,
            init_log_std=args.init_log_std,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )
    critics = create_critic_ensemble(
        encoder_factory=make_encoder,
        head_factory=make_head,
        num_heads=args.num_heads,
        rngs=rngs,
    )
    targets = nnx.clone(critics)

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch):
        if epoch % args.eval_every != 0:
            return
        results = execute_policy(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            alpha=args.alpha,
            num_time_steps=env.num_time_steps,
            num_episodes=args.num_eval_episodes,
            stochastic=False,
        )
        returns = results["rewards"].sum(axis=1)
        N = returns.shape[0]
        risk_param = (args.alpha - 1.0) / args.alpha
        J_alpha = (logsumexp(risk_param * returns) - jnp.log(N)) / risk_param
        base_entropy = policy.entropy()
        print(
            f"Epoch {epoch:3d} | "
            f"J_alpha={float(J_alpha):.3f} | "
            f"mean_R={float(jnp.mean(returns)):.3f} | "
            f"min_R={float(jnp.min(returns)):.3f} | "
            f"max_R={float(jnp.max(returns)):.3f} | "
            f"base_H={float(base_entropy):.3f}"
        )

    rng_key, sub_key = random.split(rng_key)
    policy = actor_critic(
        rng_key=sub_key,
        num_time_steps=env.num_time_steps,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        policy=policy,
        critics=critics,
        targets=targets,
        alpha=args.alpha,
        entropy_mult=args.entropy_mult,
        entropy_lr=args.entropy_lr,
        entropy_decay=args.entropy_decay,
        num_epochs=args.num_epochs,
        num_sim_envs=args.num_sim_envs,
        num_steps_per_epoch=args.num_steps_per_epoch,
        num_design_samples=args.num_design_samples,
        max_buffer_size=args.max_buffer_size,
        min_buffer_size=args.min_buffer_size,
        batch_size=args.batch_size,
        discount=args.discount,
        policy_lr=args.policy_lr,
        critic_lr=args.critic_lr,
        polyak_lr=args.polyak_lr,
        window_length=args.window_length,
        burn_in_length=args.burn_in_length,
        callback=callback,
    )
    print("\nTraining complete.")

    if args.no_plot:
        return

    rng_key, sub_key = random.split(rng_key)
    result = execute_policy(
        rng_key=sub_key,
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=args.alpha,
        num_time_steps=env.num_time_steps,
        num_episodes=args.num_eval_episodes,
        stochastic=False,
    )
    plot_trajectories(result["observations"], result["designs"])


if __name__ == "__main__":
    main()
