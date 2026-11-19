"""Risk-sensitive soft actor-critic with a permutation-invariant deep-set encoder on the location-finding BA-MDP."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import jax.numpy as jnp
from distrax import Block
from flax import nnx
from jax import random

from robayesed.bamdp import actor_critic
from robayesed.bamdp import smc_for_bamdp
from robayesed.critic import CriticHead
from robayesed.critic import create_pooling_critic_ensemble
from robayesed.envs import create_location_bamdp
from robayesed.envs import create_location_ssm
from robayesed.inference import FlowProposalHead
from robayesed.inference import PoolingProposal
from robayesed.inference import create_learned_independent_kernel
from robayesed.inference import create_learned_random_walk_kernel
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_cov_proposal
from robayesed.policy import MLP
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.policy import TransitionTokenizer
from robayesed.utils import format_metrics
from robayesed.utils import save_module_state


def main():
    """Train RSAC on the location-finding BA-MDP, logging SMC evaluations to CSV and saving the policy."""
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-sim-envs", type=int, default=128)
    p.add_argument("--num-time-steps", type=int, default=30)
    p.add_argument("--num-belief-particles", type=int, default=1024)

    p.add_argument("--alpha", type=float, default=0.995)
    p.add_argument("--discount", type=float, default=0.9)
    p.add_argument("--slew-rate", type=float, default=0.0)
    p.add_argument(
        "--exponent",
        type=float,
        default=2.0,
        help="Power applied to the Euclidean source distance in the location likelihood.",
    )
    p.add_argument(
        "--noise-scale",
        type=float,
        default=0.5,
        help="Observation noise standard deviation in the location likelihood.",
    )

    p.add_argument("--custom-rwmh-scale", type=float, default=0.35)
    p.add_argument("--num-mcmc-moves", type=int, default=3)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument(
        "--proposal-type",
        type=str,
        default="learned-imh",
        choices=("custom-rwmh", "learned-rwmh", "learned-imh"),
    )
    p.add_argument("--proposal-encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--proposal-encoder-pooling", type=int, default=64)
    p.add_argument("--proposal-context-hidden", type=int, nargs="+", default=(128,))
    p.add_argument("--proposal-flow-layers", type=int, default=4)
    p.add_argument("--proposal-flow-conditioner-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--proposal-flow-init-log-scale", type=float, default=0.0)
    p.add_argument("--proposal-flow-log-scale-clip", type=float, default=3.0)

    p.add_argument("--num-learning-epochs", type=int, default=10_000)
    p.add_argument("--num-shared-updates", type=int, default=128)
    p.add_argument("--shared-batch-size", type=int, default=4096)
    p.add_argument("--proposal-batch-size", type=int, default=128)
    p.add_argument("--max-buffer-size", type=int, default=100_000)
    p.add_argument("--min-buffer-size", type=int, default=5_000)
    p.add_argument("--num-design-samples", type=int, default=16)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)

    p.add_argument("--policy-learning-rate", type=float, default=1e-4)
    p.add_argument("--critic-learning-rate", type=float, default=3e-4)
    p.add_argument("--polyak-learning-rate", type=float, default=0.001)
    p.add_argument("--proposal-learning-rate", type=float, default=3e-4)

    p.add_argument("--entropy-learning-rate", type=float, default=1e-4)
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
    p.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Directory in which to create a timestamped training-run folder.",
    )

    args = p.parse_args()
    if args.exponent <= 0.0:
        p.error("--exponent must be positive")
    if args.noise_scale <= 0.0:
        p.error("--noise-scale must be positive")

    run_dir = Path(args.runs_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    policy_checkpoint = run_dir / "policy.pkl"
    metrics_path = run_dir / "metrics.csv"
    metrics_file = metrics_path.open("w", newline="")
    metrics_writer = csv.DictWriter(
        metrics_file,
        fieldnames=(
            "epoch",
            "j_alpha",
            "return_mean",
            "return_min",
            "return_max",
            "policy_base_entropy",
            "belief_move_acceptance",
        ),
    )
    metrics_writer.writeheader()
    metrics_file.flush()
    print(f"Saving evaluation metrics to {metrics_path}")

    ssm = create_location_ssm(
        exponent=args.exponent,
        noise_scale=args.noise_scale,
    )
    rngs = nnx.Rngs(args.seed)

    if args.proposal_type == "custom-rwmh":
        kernel = create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=args.custom_rwmh_scale),
            num_moves=args.num_mcmc_moves,
        )
    else:
        if args.proposal_type == "learned-imh":
            proposal_loc = ssm.prior.mean
            create_kernel = create_learned_independent_kernel
        else:
            proposal_loc = jnp.zeros(ssm.param_dim)
            create_kernel = create_learned_random_walk_kernel
        proposal_encoder = PoolingEncoder(
            tokenizer=TransitionTokenizer(
                obs_dim=ssm.obs_dim,
                design_dim=ssm.design_dim,
                normalizer=ssm.normalizer,
            ),
            hidden_dim=args.proposal_encoder_hidden,
            pooling_dim=args.proposal_encoder_pooling,
            rngs=rngs,
        )
        proposal_head = FlowProposalHead(
            in_dim=proposal_encoder.dim,
            hidden_dim=args.proposal_context_hidden,
            param_dim=ssm.param_dim,
            loc=proposal_loc,
            scale=jnp.sqrt(jnp.diag(ssm.prior.cov)),
            num_layers=args.proposal_flow_layers,
            conditioner_hidden=args.proposal_flow_conditioner_hidden,
            init_log_scale=args.proposal_flow_init_log_scale,
            log_scale_clip=args.proposal_flow_log_scale_clip,
            rngs=rngs,
        )
        proposal = PoolingProposal(encoder=proposal_encoder, head=proposal_head)
        kernel = create_kernel(
            proposal=proposal,
            num_moves=args.num_mcmc_moves,
        )

    env = create_location_bamdp(
        kernel=kernel,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
        exponent=args.exponent,
        noise_scale=args.noise_scale,
    )
    clone = create_location_bamdp(
        kernel=create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=args.custom_rwmh_scale),
            num_moves=args.num_mcmc_moves,
        ),
        num_particles=args.num_eval_belief_particles,
        ess_threshold=args.ess_threshold,
        exponent=args.exponent,
        noise_scale=args.noise_scale,
    )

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
        metrics_writer.writerow(
            {
                "epoch": epoch,
                "j_alpha": float(J_alpha),
                "return_mean": float(jnp.mean(returns)),
                "return_min": float(jnp.min(returns)),
                "return_max": float(jnp.max(returns)),
                "policy_base_entropy": float(base_entropy),
                "belief_move_acceptance": float(move_acceptance),
            }
        )
        metrics_file.flush()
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
        proposal_learning_rate=args.proposal_learning_rate,
        proposal_batch_size=args.proposal_batch_size,
        evaluation_callback=evaluation_callback,
    )
    save_module_state(policy_checkpoint, policy)
    metrics_file.close()
    print(f"Saved evaluation metrics to {metrics_path}")
    print(f"Saved trained design policy to {policy_checkpoint}")
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
