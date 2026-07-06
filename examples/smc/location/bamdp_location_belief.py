"""
Score-climbing belief-conditioned policy for the location-finding BA-MDP.
The belief rejuvenation kernel is selectable: the handcrafted covariance-
preconditioned random walk, or a learned proposal (amortized
independence-MH or preconditioned random walk) trained alongside the
design policy.
"""

import argparse

from distrax import Block
from flax import nnx
from jax import random
import jax.numpy as jnp

from rsed.bamdp import score_climbing
from rsed.bamdp import smc_for_bamdp
from rsed.envs import create_location_bamdp
from rsed.envs import create_location_ssm
from rsed.inference import HistoryGaussProposal
from rsed.inference import PooledTransitionEncoder
from rsed.inference import create_learned_independence_kernel
from rsed.inference import create_learned_random_walk_kernel
from rsed.inference import make_cov_proposal
from rsed.inference.rwmh import create_random_walk_kernel
from rsed.policy import AttentionBeliefEncoder
from rsed.policy import BeliefGaussPolicy
from rsed.policy import GaussDecoder
from rsed.policy import MultiHeadGaussDecoder
from rsed.policy import Tanh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-time-steps", type=int, default=30)
    p.add_argument("--num-history-particles", type=int, default=2048)
    p.add_argument("--num-belief-particles", type=int, default=64)

    p.add_argument("--alpha", type=float, default=5.0)
    p.add_argument("--slew-rate", type=float, default=0.0)

    p.add_argument(
        "--proposal-type",
        type=str,
        default="custom-rwmh",
        choices=("custom-rwmh", "learned-rwmh", "learned-imh"),
    )
    p.add_argument("--custom-rwmh-scale", type=float, default=1.0)
    p.add_argument("--proposal-encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--proposal-encoder-pooling", type=int, default=64)
    p.add_argument("--proposal-head-hidden", type=int, nargs="+", default=(128,))

    p.add_argument("--ess-threshold", type=float, default=0.75)
    p.add_argument("--num-mcmc-moves", type=int, default=3)

    p.add_argument("--policy-encoder-hidden", type=int, default=256)
    p.add_argument("--policy-encoder-num-heads", type=int, default=16)
    p.add_argument("--policy-encoder-num-blocks", type=int, default=1)
    p.add_argument("--policy-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-init-log-std", type=float, default=0.0)
    p.add_argument("--policy-min-log-std", type=float, default=-5.0)
    p.add_argument("--policy-max-log-std", type=float, default=2.0)

    p.add_argument("--num-epochs", type=int, default=10_000)
    p.add_argument("--policy-batch-size", type=int, default=1024)
    p.add_argument("--policy-learning-rate", type=float, default=3e-4)
    p.add_argument("--proposal-learning-rate", type=float, default=1e-4)
    p.add_argument("--proposal-batch-size", type=int, default=1024)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)
    p.add_argument("--entropy-mult", type=float, default=0.0)

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--num-eval-episodes", type=int, default=4096)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    ssm = create_location_ssm()
    rngs = nnx.Rngs(args.seed)

    if args.proposal_type == "custom-rwmh":
        kernel = create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=args.custom_rwmh_scale),
            num_moves=args.num_mcmc_moves,
        )
    else:
        if args.proposal_type == "learned-imh":
            proposal_loc = ssm.prior.mean
            create_kernel = create_learned_independence_kernel
        else:
            proposal_loc = jnp.zeros(ssm.param_dim)
            create_kernel = create_learned_random_walk_kernel
        proposal = HistoryGaussProposal(
            encoder=PooledTransitionEncoder(
                obs_dim=ssm.obs_dim,
                design_dim=ssm.design_dim,
                hidden_dim=args.proposal_encoder_hidden,
                pooling_dim=args.proposal_encoder_pooling,
                rngs=rngs,
            ),
            hidden_dim=args.proposal_head_hidden,
            param_dim=ssm.param_dim,
            loc=proposal_loc,
            scale=jnp.sqrt(jnp.diag(ssm.prior.cov)),
            rngs=rngs,
        )
        kernel = create_kernel(
            proposal=proposal,
            num_moves=args.num_mcmc_moves,
        )
    env = create_location_bamdp(
        kernel=kernel,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    prior_mean = env.dynamics.prior.mean
    prior_std = jnp.sqrt(jnp.diag(env.dynamics.prior.cov))

    encoder = AttentionBeliefEncoder(
        particle_dim=env.param_dim,
        hidden_dim=args.policy_encoder_hidden,
        num_heads=args.policy_encoder_num_heads,
        num_blocks=args.policy_encoder_num_blocks,
        output_dim=args.policy_encoder_hidden,
        prior_mean=prior_mean,
        prior_std=prior_std,
        rngs=rngs,
    )
    # decoder = GaussDecoder(
    #     input_dim=args.policy_encoder_hidden + env.obs_dim,
    #     hidden_dim=args.policy_head_hidden,
    #     output_dim=env.design_dim,
    #     init_log_std=args.policy_init_log_std,
    #     min_log_std=args.policy_min_log_std,
    #     max_log_std=args.policy_max_log_std,
    #     rngs=rngs,
    # )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.policy_encoder_hidden + env.obs_dim,
        hidden_dim=args.policy_head_hidden,
        output_dim=env.design_dim,
        init_log_std=args.policy_init_log_std,
        min_log_std=args.policy_min_log_std,
        max_log_std=args.policy_max_log_std,
        rngs=rngs,
    )
    policy = BeliefGaussPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
        alpha=args.alpha,
    )

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch, diagnostics=None):
        if epoch % args.eval_every != 0:
            return
        history, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            alpha=args.alpha,
            slew_rate=0.0,
            num_time_steps=args.num_time_steps,
            num_particles=args.num_eval_episodes,
            ess_threshold=0.0,
            stochastic=False,
        )
        risk_param = (args.alpha - 1.0) / args.alpha
        J_alpha = log_evidence / risk_param
        returns = jnp.sum(history.rewards, axis=0)
        base_entropy = policy.entropy()

        if diagnostics is None or diagnostics["kernel_losses"].size == 0:
            kernel_loss = float("nan")
        else:
            kernel_loss = float(jnp.mean(diagnostics["kernel_losses"]))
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
            f"kernel_loss={kernel_loss:.3f} | "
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
        entropy_mult=args.entropy_mult,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_history_particles,
        ess_threshold=args.ess_threshold,
        num_epochs=args.num_epochs,
        policy_batch_size=args.policy_batch_size,
        policy_learning_rate=args.policy_learning_rate,
        proposal_learning_rate=args.proposal_learning_rate,
        proposal_batch_size=args.proposal_batch_size,
        max_gradient_norm=args.max_gradient_norm,
        callback=callback,
    )
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
