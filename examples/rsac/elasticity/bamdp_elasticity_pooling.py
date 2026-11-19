"""Risk-sensitive soft actor-critic with a deep-set encoder on the constant elasticity of substitution BA-MDP."""

import argparse

import jax.numpy as jnp
from distrax import Block
from flax import nnx
from jax import random

from robayesed.bamdp import actor_critic
from robayesed.bamdp import smc_for_bamdp
from robayesed.critic import CriticHead
from robayesed.critic import create_pooling_critic_ensemble
from robayesed.envs import create_elasticity_bamdp
from robayesed.envs.models.elasticity import make_elasticity_proposal
from robayesed.inference import create_random_walk_kernel
from robayesed.policy import MLP
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.utils import format_metrics


def main():
    """Train RSAC on the CES BA-MDP, printing periodic SMC evaluations of the policy."""
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-sim-envs", type=int, default=128)
    p.add_argument("--num-time-steps", type=int, default=10)
    p.add_argument("--num-belief-particles", type=int, default=1024)

    p.add_argument("--alpha", type=float, default=0.995)
    p.add_argument("--discount", type=float, default=0.9)
    p.add_argument("--slew-rate", type=float, default=0.0)

    p.add_argument("--custom-rwmh-scale", type=float, default=0.35)
    p.add_argument("--num-mcmc-moves", type=int, default=3)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--num-learning-epochs", type=int, default=20_000)
    p.add_argument("--num-shared-updates", type=int, default=128)
    p.add_argument("--shared-batch-size", type=int, default=4096)
    p.add_argument("--max-buffer-size", type=int, default=100_000)
    p.add_argument("--min-buffer-size", type=int, default=10_000)
    p.add_argument("--num-design-samples", type=int, default=16)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)

    p.add_argument("--policy-learning-rate", type=float, default=3e-4)
    p.add_argument("--critic-learning-rate", type=float, default=3e-4)
    p.add_argument("--polyak-learning-rate", type=float, default=0.005)

    p.add_argument("--entropy-learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy-init-mult", type=float, default=1.0)
    p.add_argument("--entropy-decay-rate", type=float, default=1.0 / 1.4e4)

    p.add_argument("--policy-encoder-pooling", type=int, default=64)
    p.add_argument("--policy-encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--policy-head-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--policy-init-log-std", type=float, default=-0.5)
    p.add_argument("--policy-min-log-std", type=float, default=-20.0)
    p.add_argument("--policy-max-log-std", type=float, default=0.0)

    p.add_argument("--critic-encoder-pooling", type=int, default=64)
    p.add_argument("--critic-encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--critic-head-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--critic-ensemble-size", type=int, default=2)

    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--num-eval-history-particles", type=int, default=1024)
    p.add_argument("--num-eval-belief-particles", type=int, default=1024)

    args = p.parse_args()

    kernel = create_random_walk_kernel(
        proposal_fn=make_elasticity_proposal(scale=args.custom_rwmh_scale),
        num_moves=args.num_mcmc_moves,
    )
    env = create_elasticity_bamdp(
        kernel=kernel,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )
    clone = create_elasticity_bamdp(
        kernel=create_random_walk_kernel(
            proposal_fn=make_elasticity_proposal(scale=args.custom_rwmh_scale),
            num_moves=args.num_mcmc_moves,
        ),
        num_particles=args.num_eval_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    rngs = nnx.Rngs(args.seed)

    def make_critic_encoder(rngs):
        return PoolingEncoder(
            tokenizer=PairTokenizer(
                obs_dim=env.obs_dim,
                design_dim=env.design_dim,
                normalizer=env.normalizer,
            ),
            hidden_dim=args.critic_encoder_hidden,
            pooling_dim=args.critic_encoder_pooling,
            rngs=rngs,
        )

    def make_critic_head(rngs):
        return CriticHead(
            decoder=MLP(
                input_dim=args.critic_encoder_pooling + env.obs_dim + 2 * env.design_dim,
                hidden_dim=args.critic_head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        )

    policy = GaussPoolingPolicy(
        encoder=PoolingEncoder(
            tokenizer=PairTokenizer(
                obs_dim=env.obs_dim,
                design_dim=env.design_dim,
                normalizer=env.normalizer,
            ),
            hidden_dim=args.policy_encoder_hidden,
            pooling_dim=args.policy_encoder_pooling,
            rngs=rngs,
        ),
        decoder=MultiHeadGaussDecoder(
            input_dim=args.policy_encoder_pooling + env.obs_dim + env.design_dim,
            hidden_dim=args.policy_head_hidden,
            output_dim=env.design_dim,
            init_log_std=args.policy_init_log_std,
            min_log_std=args.policy_min_log_std,
            max_log_std=args.policy_max_log_std,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )
    critics = create_pooling_critic_ensemble(
        encoder_factory=make_critic_encoder,
        head_factory=make_critic_head,
        num_heads=args.critic_ensemble_size,
        rngs=rngs,
    )
    targets = nnx.clone(critics)

    rng_key = random.PRNGKey(args.seed)

    def evaluation_callback(epoch):
        if epoch % args.eval_every != 0:
            return
        history, _, log_evidence, _, belief_info = smc_for_bamdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            dynamics=clone.dynamics,
            reward_fn=clone.reward_fn,
            alpha=args.alpha,
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=args.num_time_steps,
            num_particles=args.num_eval_history_particles,
            ess_threshold=0.0,
            stochastic=True,
        )
        risk_param = (args.alpha - 1.0) / args.alpha
        J_alpha = log_evidence / risk_param
        returns = jnp.sum(history.rewards, axis=0)
        base_entropy = policy.entropy()
        move_acceptance = jnp.nanmean(belief_info.move_acceptance)
        print(
            format_metrics(
                {
                    "eval/J_alpha": float(J_alpha),
                    "eval/return_mean": float(jnp.mean(returns)),
                    "eval/return_min": float(jnp.min(returns)),
                    "eval/return_max": float(jnp.max(returns)),
                    "policy/base_entropy": float(base_entropy),
                    "belief/move_accept": float(move_acceptance),
                    "time/epoch": epoch,
                }
            )
        )

    rng_key, sub_key = random.split(rng_key)
    policy = actor_critic(
        rng_key=sub_key,
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=args.alpha,
        discount=args.discount,
        slew_rate=args.slew_rate,
        entropy_init_mult=args.entropy_init_mult,
        num_time_steps=args.num_time_steps,
        num_sim_envs=args.num_sim_envs,
        max_buffer_size=args.max_buffer_size,
        min_buffer_size=args.min_buffer_size,
        num_learning_epochs=args.num_learning_epochs,
        num_shared_updates=args.num_shared_updates,
        shared_batch_size=args.shared_batch_size,
        num_design_samples=args.num_design_samples,
        policy_learning_rate=args.policy_learning_rate,
        critic_learning_rate=args.critic_learning_rate,
        polyak_learning_rate=args.polyak_learning_rate,
        entropy_learning_rate=args.entropy_learning_rate or None,
        entropy_decay_rate=args.entropy_decay_rate,
        max_gradient_norm=args.max_gradient_norm,
        evaluation_callback=evaluation_callback,
    )
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
