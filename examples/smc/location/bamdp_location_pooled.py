"""
Score-climbing deep-set history policy for the location-finding BA-MDP.
The belief rejuvenation kernel is selectable: the handcrafted covariance-
preconditioned random walk, or a learned proposal (amortized
independence-MH or preconditioned random walk) trained alongside the
design policy.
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
from rsed.envs import create_location_bamdp
from rsed.envs import create_location_ssm
from rsed.inference import HistoryGaussProposal
from rsed.inference import PooledTransitionEncoder
from rsed.inference import create_learned_independence_kernel
from rsed.inference import create_learned_random_walk_kernel
from rsed.inference import make_cov_proposal
from rsed.inference.rwmh import create_random_walk_kernel
from rsed.policy import GaussDecoder
from rsed.policy import MultiHeadGaussDecoder
from rsed.policy import PooledHistoryEncoder
from rsed.policy import PooledHistoryGaussPolicy
from rsed.policy import Tanh

# jax.config.update("jax_enable_x64", True)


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

    p.add_argument("--policy-encoder-pooling", type=int, default=256)
    p.add_argument("--policy-encoder-hidden", type=int, nargs="+", default=(256, 256))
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
        # The independence proposal models theta itself; the random-walk
        # proposal models the step increment, hence the zero location.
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

    encoder = PooledHistoryEncoder(
        obs_dim=env.obs_dim,
        design_dim=env.design_dim,
        hidden_dim=args.policy_encoder_hidden,
        pooling_dim=args.policy_encoder_pooling,
        normalizer=env.normalizer,
        rngs=rngs,
    )
    # decoder = GaussDecoder(
    #     input_dim=args.policy_encoder_pooling,
    #     hidden_dim=args.policy_head_hidden,
    #     output_dim=env.design_dim,
    #     init_log_std=args.policy_init_log_std,
    #     min_log_std=args.policy_min_log_std,
    #     max_log_std=args.policy_max_log_std,
    #     rngs=rngs,
    # )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.policy_encoder_pooling,
        hidden_dim=args.policy_head_hidden,
        output_dim=env.design_dim,
        init_log_std=args.policy_init_log_std,
        min_log_std=args.policy_min_log_std,
        max_log_std=args.policy_max_log_std,
        rngs=rngs,
    )
    policy = PooledHistoryGaussPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
    )

    rng_key = random.PRNGKey(args.seed)

    def _fmt_stats(arr):
        q = jnp.quantile(arr, jnp.array([0.05, 0.5, 0.95]))
        return (
            f"min={float(jnp.min(arr)):.2f} "
            f"p5={float(q[0]):.2f} "
            f"p50={float(q[1]):.2f} "
            f"p95={float(q[2]):.2f} "
            f"max={float(jnp.max(arr)):.2f}"
        )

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
        J_alpha = float(log_evidence / risk_param)
        returns = jnp.sum(history.rewards, axis=0)
        base_entropy = float(policy.entropy())

        # Per-step weighted reward, log-weight degeneracy on the eval rollout.
        weighted_rewards_t = jnp.sum(history.rewards * history.weights, axis=1)
        final_lw = history.log_weights[-1]
        log_w_var = float(jnp.var(final_lw))
        max_norm_tail = float(jnp.max(final_lw) - jax.nn.logsumexp(final_lw))

        lines = [
            f"=== Epoch {epoch:5d} ============================================",
            f"  eval/J_alpha    : {J_alpha:.4f}",
            f"  eval/return     : min={float(jnp.min(returns)):.3f} "
            f"max={float(jnp.max(returns)):.3f} "
            f"mean={float(jnp.mean(returns)):.3f}",
            f"  eval/reward_t   : {_fmt_stats(weighted_rewards_t[1:])}  (per-step weighted)",
            f"  eval/log_w_dgcy : var={log_w_var:.4f}  max_tail={max_norm_tail:.3f}",
            f"  policy/base_H   : {base_entropy:.3f}",
        ]

        if diagnostics is not None:
            history_info = diagnostics["history_info"]
            belief_info = diagnostics["belief_info"]
            traced_indices = diagnostics["traced_indices"]
            losses = diagnostics["losses"]
            grad_norms = diagnostics["grad_norms"]

            unique_per_step = jnp.array(
                [int(jnp.unique(traced_indices[t]).size) for t in range(traced_indices.shape[0])]
            )

            lines.append(f"  smc/outer_ESS   : {_fmt_stats(history_info.ess)}  " f"(of {args.num_history_particles})")
            lines.append(
                f"  smc/genealogy   : min={int(jnp.min(unique_per_step))} "
                f"p50={int(jnp.median(unique_per_step))} "
                f"max={int(jnp.max(unique_per_step))}  "
                f"survivors@T={int(unique_per_step[-1])}/{args.num_history_particles}"
            )
            outer_resample_frac = float(jnp.mean(history_info.resampled.astype(jnp.float32)))
            if bool(jnp.any(jnp.isfinite(belief_info.ess))):
                lines.append(f"  smc/inner_ESS   : {_fmt_stats(belief_info.ess)}  " f"(of {args.num_belief_particles})")
                ess_per_step_min = belief_info.ess.min(axis=1)
                ess_per_step_mean = belief_info.ess.mean(axis=1)
                worst_t = int(jnp.argmin(ess_per_step_min))
                lines.append(
                    f"  smc/inner_ESS_t : worst@t={worst_t} (min={float(ess_per_step_min[worst_t]):.2f})  "
                    f"step_means: min={float(jnp.min(ess_per_step_mean)):.2f} "
                    f"mean={float(jnp.mean(ess_per_step_mean)):.2f}"
                )
                acc_finite = belief_info.move_acceptance[jnp.isfinite(belief_info.move_acceptance)]
                if acc_finite.size > 0:
                    lines.append(f"  smc/kernel_acc  : {_fmt_stats(acc_finite)}")
                else:
                    lines.append("  smc/kernel_acc  : n/a (no kernel fires)")
                inner_resample_frac = float(jnp.mean(belief_info.resampled.astype(jnp.float32)))
                lines.append(
                    f"  smc/resample    : outer={outer_resample_frac:.3f}  " f"inner={inner_resample_frac:.3f}"
                )
            else:
                lines.append("  smc/inner_ESS   : n/a (closed-form belief)")
                lines.append(f"  smc/resample    : outer={outer_resample_frac:.3f}  inner=n/a")
            lines.append(
                f"  m_step/loss     : mean={float(jnp.mean(losses)):.4f} "
                f"std={float(jnp.std(losses)):.4f} "
                f"(n_batches={int(losses.shape[0])})"
            )
            lines.append(
                f"  m_step/grad_norm: mean={float(jnp.mean(grad_norms)):.4f} " f"max={float(jnp.max(grad_norms)):.4f}"
            )
            kernel_losses = diagnostics["kernel_losses"]
            if kernel_losses.size > 0:
                lines.append(
                    f"  m_step/kernel   : mean={float(jnp.mean(kernel_losses)):.4f} "
                    f"std={float(jnp.std(kernel_losses)):.4f} "
                    f"(n_batches={int(kernel_losses.shape[0])})"
                )
        else:
            lines.append("  (initial eval — no E/M diagnostics yet)")

        lines.append("")
        print("\n".join(lines), flush=True)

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
