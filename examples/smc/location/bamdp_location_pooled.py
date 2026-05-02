"""
Score-climbing deep-set history policy for the location-finding BA-MDP.
"""

import argparse

from distrax import Block
from flax import nnx
import jax
from jax import random
import jax.numpy as jnp
import matplotlib.pyplot as plt

from rsed.bamdp.smc import score_climbing
from rsed.bamdp.smc import smc_for_bamdp
from rsed.envs import create_location_bamdp
from rsed.inference.rwmh import create_random_walk_kernel
from rsed.inference.rwmh import make_cov_proposal
from rsed.policy import GaussDecoder
from rsed.policy import MultiHeadGaussDecoder
from rsed.policy import PooledHistoryGaussPolicy
from rsed.policy import PooledHistoryEncoder
from rsed.policy import Tanh

# jax.config.update("jax_enable_x64", True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-time-steps", type=int, default=30)
    p.add_argument("--num-history-particles", type=int, default=16000)
    p.add_argument("--num-belief-particles", type=int, default=128)

    p.add_argument("--alpha", type=float, default=1.05)
    p.add_argument("--slew-rate", type=float, default=0.0)

    p.add_argument("--rwmh-scale", type=float, default=1.0)
    p.add_argument("--rwmh-num-moves", type=int, default=5)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--encoder-pooling", type=int, default=64)
    p.add_argument("--encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--head-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--init-log-std", type=float, default=0.0)
    p.add_argument("--min-log-std", type=float, default=-5.0)
    p.add_argument("--max-log-std", type=float, default=2.0)

    p.add_argument("--num-epochs", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--entropy-mult", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=100.0)

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--num-eval-episodes", type=int, default=1024)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    kernel = create_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=args.rwmh_scale),
        num_moves=args.rwmh_num_moves,
    )
    env = create_location_bamdp(
        kernel=kernel,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    rngs = nnx.Rngs(args.seed)

    encoder = PooledHistoryEncoder(
        obs_dim=env.obs_dim,
        design_dim=env.design_dim,
        hidden_dim=args.encoder_hidden,
        pooling_dim=args.encoder_pooling,
        rngs=rngs,
    )
    # decoder = GaussDecoder(
    #     input_dim=args.encoder_pooling,
    #     hidden_dim=args.head_hidden,
    #     output_dim=env.design_dim,
    #     init_log_std=args.init_log_std,
    #     min_log_std=args.min_log_std,
    #     max_log_std=args.max_log_std,
    #     rngs=rngs,
    # )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.encoder_pooling,
        hidden_dim=args.head_hidden,
        output_dim=env.design_dim,
        init_log_std=args.init_log_std,
        min_log_std=args.min_log_std,
        max_log_std=args.max_log_std,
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
            num_time_steps=env.num_time_steps,
            num_particles=args.num_eval_episodes,
            alpha=args.alpha,
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            slew_rate=0.0,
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
        else:
            lines.append("  (initial eval — no E/M diagnostics yet)")

        lines.append("")
        print("\n".join(lines), flush=True)

    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        num_time_steps=env.num_time_steps,
        num_particles=args.num_history_particles,
        alpha=args.alpha,
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        slew_rate=args.slew_rate,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        entropy_mult=args.entropy_mult,
        learning_rate=args.learning_rate,
        ess_threshold=args.ess_threshold,
        callback=callback,
    )
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
