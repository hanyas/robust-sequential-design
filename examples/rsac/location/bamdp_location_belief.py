"""
Risk-sensitive soft actor-critic with a belief-conditioned encoder on
the location-finding BA-MDP.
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
from rsed.critic import create_belief_critic_ensemble
from rsed.envs import create_location_bamdp
from rsed.inference.mala import create_mala_kernel
from rsed.policy import MLP
from rsed.policy import BeliefGaussPolicy
from rsed.policy import GaussDecoder
from rsed.policy import MCBeliefEncoder
from rsed.policy import RecurrentUniformPolicy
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
        axes[i].set_ylabel(f"obs[{i}]")
        axes[i].grid(True)

    for i in range(design_dim):
        axes[obs_dim + i].plot(designs[:, :, i].T, color="darkorange", alpha=0.4, lw=1)
        axes[obs_dim + i].set_ylabel(f"design[{i}]")
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.suptitle("Location-finding BA-MDP RSAC (belief encoder)", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=30)
    p.add_argument("--num-belief-particles", type=int, default=128)

    p.add_argument("--alpha", type=float, default=1.05)
    p.add_argument("--discount", type=float, default=0.995)
    p.add_argument("--entropy-mult", type=float, default=0.2)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--mala-step-size", type=float, default=0.05)
    p.add_argument("--mala-num-moves", type=int, default=3)

    p.add_argument("--num-epochs", type=int, default=10000)
    p.add_argument("--num-episodes-per-epoch", type=int, default=128)
    p.add_argument("--num-steps-per-epoch", type=int, default=64)
    p.add_argument("--num-init-episodes", type=int, default=512)
    p.add_argument("--num-action-samples", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=4_000)

    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--polyak-lr", type=float, default=0.005)

    p.add_argument("--encoder-hidden", type=int, default=128)
    p.add_argument("--encoder-num-heads", type=int, default=8)
    p.add_argument("--encoder-num-blocks", type=int, default=1)
    p.add_argument("--head-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--init-log-std", type=float, default=-0.5)
    p.add_argument("--num-heads", type=int, default=2)

    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--num-eval-episodes", type=int, default=1024)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    kernel = create_mala_kernel(
        step_size=args.mala_step_size,
        num_moves=args.mala_num_moves,
    )
    env = create_location_bamdp(
        kernel=kernel,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    rngs = nnx.Rngs(args.seed)

    prior_mean = env.dynamics.prior.mean
    prior_std = jnp.sqrt(jnp.diag(env.dynamics.prior.cov))

    def make_encoder(rngs):
        return MCBeliefEncoder(
            particle_dim=env.param_dim,
            hidden_dim=args.encoder_hidden,
            num_heads=args.encoder_num_heads,
            num_blocks=args.encoder_num_blocks,
            output_dim=args.encoder_hidden,
            prior_mean=prior_mean,
            prior_std=prior_std,
            rngs=rngs,
        )

    def make_head(rngs):
        return QHead(
            decoder=MLP(
                input_dim=args.encoder_hidden + env.obs_dim + env.design_dim,
                hidden_dim=args.head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        )

    policy = BeliefGaussPolicy(
        encoder=make_encoder(rngs),
        decoder=GaussDecoder(
            input_dim=args.encoder_hidden + env.obs_dim,
            hidden_dim=args.head_hidden,
            output_dim=env.design_dim,
            init_log_std=args.init_log_std,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
        alpha=args.alpha,
    )
    critics = create_belief_critic_ensemble(
        encoder_factory=make_encoder,
        head_factory=make_head,
        num_heads=args.num_heads,
        alpha=args.alpha,
        rngs=rngs,
    )
    target = nnx.clone(critics)
    uniform_policy = RecurrentUniformPolicy(
        low=-jnp.ones(env.design_dim),
        high=jnp.ones(env.design_dim),
    )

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
        init_policy=uniform_policy,
        target=target,
        alpha=args.alpha,
        entropy_mult=args.entropy_mult,
        num_epochs=args.num_epochs,
        num_episodes_per_epoch=args.num_episodes_per_epoch,
        num_steps_per_epoch=args.num_steps_per_epoch,
        num_init_episodes=args.num_init_episodes,
        num_action_samples=args.num_action_samples,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        discount=args.discount,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        polyak_lr=args.polyak_lr,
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
