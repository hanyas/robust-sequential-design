"""
Risk-sensitive soft actor-critic with a permutation-invariant deep-set
encoder on the location-finding BA-MDP.
"""

import argparse
import math

from distrax import Block
from flax import nnx
from jax import random
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import matplotlib.pyplot as plt

from rsed.bamdp import actor_critic
from rsed.bamdp import execute_policy
from rsed.critic import QHead
from rsed.critic import create_pooled_critic_ensemble
from rsed.envs import create_location_bamdp
from rsed.inference.mala import create_mala_kernel
from rsed.policy import MLP
from rsed.policy import MultiHeadGaussDecoder
from rsed.policy import PooledGaussPolicy
from rsed.policy import PooledHistoryEncoder
from rsed.policy import Tanh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=30)
    p.add_argument("--num-belief-particles", type=int, default=128)

    p.add_argument("--alpha", type=float, default=1.05)
    p.add_argument("--discount", type=float, default=0.9)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--mala-step-size", type=float, default=0.05)
    p.add_argument("--mala-num-moves", type=int, default=3)

    p.add_argument("--num-epochs", type=int, default=10_000)
    p.add_argument("--num-sim-envs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--max-buffer-size", type=int, default=1000_000)
    p.add_argument("--min-buffer-size", type=int, default=100_000)
    p.add_argument("--num-steps-per-epoch", type=int, default=64)
    p.add_argument("--num-design-samples", type=int, default=32)

    p.add_argument("--policy-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--polyak-lr", type=float, default=0.001)

    p.add_argument("--entropy-mult", type=float, default=1.0)
    p.add_argument("--entropy-decay", type=float, default=1.0 / 2e4)
    p.add_argument("--entropy-lr", type=float, default=3e-4)

    p.add_argument("--encoder-pooling", type=int, default=64)
    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--init-log-std", type=float, default=-0.5)
    p.add_argument("--min-log-std", type=float, default=-20.0)
    p.add_argument("--max-log-std", type=float, default=0.0)
    p.add_argument("--num-heads", type=int, default=2)

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--num-eval-envs", type=int, default=1024)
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

    def make_encoder(rngs):
        return PooledHistoryEncoder(
            obs_dim=env.obs_dim,
            design_dim=env.design_dim,
            hidden_dim=args.encoder_hidden,
            pooling_dim=args.encoder_pooling,
            normalizer=env.normalizer,
            rngs=rngs,
        )

    def make_head(rngs):
        return QHead(
            decoder=MLP(
                input_dim=args.encoder_pooling + env.design_dim,
                hidden_dim=args.head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        )

    policy = PooledGaussPolicy(
        encoder=make_encoder(rngs),
        decoder=MultiHeadGaussDecoder(
            input_dim=args.encoder_pooling,
            hidden_dim=args.head_hidden,
            output_dim=env.design_dim,
            init_log_std=args.init_log_std,
            min_log_std=args.min_log_std,
            max_log_std=args.max_log_std,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )
    critics = create_pooled_critic_ensemble(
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
            num_episodes=args.num_eval_envs,
            stochastic=True,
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
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        policy=policy,
        critics=critics,
        targets=targets,
        alpha=args.alpha,
        num_epochs=args.num_epochs,
        num_sim_envs=args.num_sim_envs,
        num_time_steps=env.num_time_steps,
        num_design_samples=args.num_design_samples,
        num_steps_per_epoch=args.num_steps_per_epoch,
        max_buffer_size=args.max_buffer_size,
        min_buffer_size=args.min_buffer_size,
        batch_size=args.batch_size,
        discount=args.discount,
        policy_lr=args.policy_lr,
        critic_lr=args.critic_lr,
        polyak_lr=args.polyak_lr,
        entropy_lr=args.entropy_lr,
        entropy_mult=args.entropy_mult,
        entropy_decay=args.entropy_decay,
        callback=callback,
    )
    print("\nTraining complete.")

    if args.no_plot:
        return


if __name__ == "__main__":
    main()
