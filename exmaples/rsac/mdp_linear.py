"""
Risk-sensitive soft actor-critic on the linear MDP.
"""

import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from rsed.critic import QHead, create_critic_ensemble
from rsed.envs import create_linear_mdp
from rsed.mdp import Config, actor_critic, collect_episodes
from rsed.policy import (
    GaussDecoder,
    HistoryEncoder,
    MLP,
    RecurrentGaussPolicy,
    Tanh,
    UniformPolicy,
)

TRUE_THETA = jnp.array([14.7, 0.0, 3.0])


def plot_trajectories(observations, designs, eta):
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
    fig.suptitle(f"MDP RSAC policy (eta={eta}, theta={TRUE_THETA})", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=50)

    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--discount", type=float, default=0.99)

    p.add_argument("--num-epochs", type=int, default=25)
    p.add_argument("--num-episodes", type=int, default=32)
    p.add_argument("--num-init-episodes", type=int, default=100)
    p.add_argument("--num-gradient-steps", type=int, default=400)
    p.add_argument("-M", "--num-action-samples", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=1000)

    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--polyak-step", type=float, default=0.005)
    p.add_argument("--window-length", type=int, default=25)
    p.add_argument("--burn-in-length", type=int, default=0)

    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--cell-sizes", type=int, nargs="+", default=(64, 64))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--num-heads", type=int, default=2)

    p.add_argument("--num-rollouts", type=int, default=16)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    mdp = create_linear_mdp(theta=TRUE_THETA, horizon=args.horizon)
    rngs = nnx.Rngs(args.seed)

    def make_encoder(rngs):
        return HistoryEncoder(
            obs_dim=mdp.obs_dim,
            design_dim=mdp.design_dim,
            hidden_sizes=args.encoder_hidden,
            cell_sizes=args.cell_sizes,
            rngs=rngs,
        )

    def make_head(rngs):
        return QHead(
            decoder=MLP(
                in_dim=args.cell_sizes[-1] + mdp.design_dim,
                hidden_sizes=args.head_hidden,
                out_dim=1,
                rngs=rngs,
            )
        )

    policy = RecurrentGaussPolicy(
        encoder=make_encoder(rngs),
        decoder=GaussDecoder(
            in_dim=args.cell_sizes[-1],
            hidden_sizes=args.head_hidden,
            out_dim=mdp.design_dim,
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
    target_critics = nnx.clone(critics)
    uniform_policy = UniformPolicy(
        low=-jnp.ones(mdp.design_dim),
        high=jnp.ones(mdp.design_dim),
    )

    config = Config(
        num_epochs=args.num_epochs,
        num_episodes=args.num_episodes,
        num_init_episodes=args.num_init_episodes,
        num_gradient_steps=args.num_gradient_steps,
        num_action_samples=args.num_action_samples,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        eta=args.eta,
        alpha=args.alpha,
        discount=args.discount,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        polyak_step=args.polyak_step,
        window_length=args.window_length,
        burn_in_length=args.burn_in_length,
    )

    rng_key = random.PRNGKey(args.seed)
    rng_key, sub_key = random.split(rng_key)
    policy, _, _ = actor_critic(
        rng_key=sub_key,
        env=mdp,
        policy=policy,
        init_policy=uniform_policy,
        critics=critics,
        target_critics=target_critics,
        config=config,
    )

    print("\nTraining complete.")

    if args.no_plot:
        return

    rng_key, sub_key = random.split(rng_key)
    episodes = collect_episodes(
        rng_key=sub_key,
        horizon=mdp.horizon,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=mdp.reward_fn,
        policy=policy,
        num_episodes=args.num_rollouts,
    )
    # designs[:, 0] is the zero placeholder — drop it for plotting.
    plot_trajectories(episodes["observations"], episodes["designs"][:, 1:], args.eta)


if __name__ == "__main__":
    main()
