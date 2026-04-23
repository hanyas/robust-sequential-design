"""
Risk-sensitive soft actor-critic on the linear BA-MDP.
"""

import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from rsed.bamdp import actor_critic
from rsed.critic import QHead, create_critic_ensemble
from rsed.envs import create_linear_bamdp, create_linear_mdp, create_linear_ssm
from rsed.inference.mala import create_mala_kernel
from rsed.policy import MLP, GaussDecoder, HistoryEncoder, RecurrentGaussPolicy, Tanh, UniformPolicy
from rsed.utils import policy_evaluation_for_bamdp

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
    fig.suptitle(f"BA-MDP RSAC policy on true system", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=50)
    p.add_argument("--num-belief-particles", type=int, default=32)

    p.add_argument("--alpha", type=float, default=0.95)
    p.add_argument("--discount", type=float, default=0.99)
    p.add_argument("--entropy-mult", type=float, default=0.2)
    p.add_argument("--ess-threshold", type=float, default=0.5)

    p.add_argument("--mala-step-size", type=float, default=0.05)
    p.add_argument("--mala-num-moves", type=int, default=3)

    p.add_argument("--num-epochs", type=int, default=100)
    p.add_argument("--num-episodes-per-epoch", type=int, default=8)
    p.add_argument("--num-steps-per-epoch", type=int, default=1)
    p.add_argument("--num-action-samples", type=int, default=4)

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=500)
    p.add_argument("--num-init-episodes", type=int, default=100)

    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--num-rollouts", type=int, default=1024)

    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--polyak-lr", type=float, default=0.005)
    p.add_argument("--window-length", type=int, default=25)
    p.add_argument("--burn-in-length", type=int, default=10)

    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--cell-sizes", type=int, nargs="+", default=(64, 64))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--init-log-std", type=float, default=0.0)
    p.add_argument("--num-heads", type=int, default=2)

    args = p.parse_args()

    ssm = create_linear_ssm(num_time_steps=args.num_time_steps)
    kernel = create_mala_kernel(
        step_size=args.mala_step_size,
        num_moves=args.mala_num_moves,
    )
    env = create_linear_bamdp(
        kernel=kernel,
        alpha=args.alpha,
        num_time_steps=ssm.num_time_steps,
        ess_threshold=args.ess_threshold,
    )
    mdp = create_linear_mdp(theta=TRUE_THETA, num_time_steps=ssm.num_time_steps)

    rngs = nnx.Rngs(args.seed)

    def make_encoder(rngs):
        return HistoryEncoder(
            obs_dim=env.obs_dim,
            design_dim=env.design_dim,
            hidden_sizes=args.encoder_hidden,
            cell_sizes=args.cell_sizes,
            rngs=rngs,
        )

    def make_head(rngs):
        return QHead(
            decoder=MLP(
                in_dim=args.cell_sizes[-1] + env.design_dim,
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
            out_dim=env.design_dim,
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
    target_critics = nnx.clone(critics)
    uniform_policy = UniformPolicy(
        low=-jnp.ones(env.design_dim),
        high=jnp.ones(env.design_dim),
    )

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch):
        if epoch % args.eval_every != 0:
            return
        returns, _, _ = policy_evaluation_for_bamdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            init_obs=mdp.init_obs,
            dynamics_fn=mdp.dynamics_fn,
            reward_fn=env.reward_fn,
            init_belief=env.init_belief,
            belief_fn=env.belief_fn,
            num_time_steps=mdp.num_time_steps,
            num_rollouts=args.num_rollouts,
            num_belief_particles=args.num_belief_particles,
        )
        avg_return = jnp.mean(returns)
        print(f"Epoch {epoch + 1:3d} | AvgReturn={float(avg_return):.4f}")

    rng_key, sub_key = random.split(rng_key)
    policy = actor_critic(
        rng_key=sub_key,
        env=env,
        policy=policy,
        critics=critics,
        init_policy=uniform_policy,
        target_critics=target_critics,
        alpha=args.alpha,
        entropy_mult=args.entropy_mult,
        num_epochs=args.num_epochs,
        num_episodes=args.num_episodes,
        num_init_episodes=args.num_init_episodes,
        num_belief_particles=args.num_belief_particles,
        num_gradient_steps=args.num_gradient_steps,
        num_action_samples=args.num_action_samples,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        discount=args.discount,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        polyak_lr=args.polyak_lr,
        window_length=args.window_length,
        burn_in_length=args.burn_in_length,
        callback=callback,
    )
    print("\nTraining complete.")

    rng_key, sub_key = random.split(rng_key)
    _, observations, designs = policy_evaluation_for_bamdp(
        rng_key=sub_key,
        policy=policy,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=env.reward_fn,
        init_belief=env.init_belief,
        belief_fn=env.belief_fn,
        num_time_steps=mdp.num_time_steps,
        num_rollouts=args.num_rollouts,
        num_belief_particles=args.num_belief_particles,
    )
    plot_trajectories(observations, designs)


if __name__ == "__main__":
    main()
