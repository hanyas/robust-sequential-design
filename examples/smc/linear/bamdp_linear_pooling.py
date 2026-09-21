"""Policy-gradient deep-set (pooling) history policy for the linear BA-MDP."""

import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from robayesed.bamdp import policy_gradient
from robayesed.bamdp import smc_for_bamdp
from robayesed.envs import create_linear_bamdp
from robayesed.envs import create_linear_ssm
from robayesed.inference import FlowProposalHead
from robayesed.inference import PoolingEncoder
from robayesed.inference import PoolingProposal
from robayesed.inference import TransitionTokenizer
from robayesed.inference import create_learned_independent_kernel
from robayesed.inference import create_learned_random_walk_kernel
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_cov_proposal
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import Tanh

# jax.config.update("jax_enable_x64", True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-time-steps", type=int, default=50)
    p.add_argument("--num-history-particles", type=int, default=256)
    p.add_argument("--num-belief-particles", type=int, default=128)

    p.add_argument("--alpha", type=float, default=0.9995)
    p.add_argument("--slew-rate", type=float, default=0.01)

    p.add_argument("--ess-threshold", type=float, default=0.75)
    p.add_argument("--num-mcmc-moves", type=int, default=3)

    p.add_argument("--policy-encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-encoder-pooling", type=int, default=64)
    p.add_argument("--policy-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-init-log-std", type=float, default=0.0)
    p.add_argument("--policy-min-log-std", type=float, default=-5.0)
    p.add_argument("--policy-max-log-std", type=float, default=2.0)

    p.add_argument(
        "--proposal-type",
        type=str,
        default="custom-rwmh",
        choices=("custom-rwmh", "learned-rwmh", "learned-imh"),
    )
    p.add_argument("--custom-rwmh-scale", type=float, default=1.25)

    p.add_argument("--proposal-encoder-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--proposal-encoder-pooling", type=int, default=64)
    p.add_argument("--proposal-context-hidden", type=int, nargs="+", default=(128,))
    p.add_argument("--proposal-flow-layers", type=int, default=4)
    p.add_argument("--proposal-flow-conditioner-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--proposal-flow-init-log-scale", type=float, default=0.0)
    p.add_argument("--proposal-flow-log-scale-clip", type=float, default=3.0)

    p.add_argument("--num-epochs", type=int, default=50)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)

    p.add_argument("--policy-batch-size", type=int, default=64)
    p.add_argument("--policy-learning-rate", type=float, default=1e-3)
    p.add_argument("--proposal-learning-rate", type=float, default=1e-4)
    p.add_argument("--proposal-batch-size", type=int, default=64)

    p.add_argument("--num-eval-history-particles", type=int, default=256)
    p.add_argument("--num-eval-belief-particles", type=int, default=256)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    # enable_compilation_cache()
    ssm = create_linear_ssm()
    rngs = nnx.Rngs(args.seed)
    rng_key = random.PRNGKey(args.seed)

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
        encoder = PoolingEncoder(
            tokenizer=TransitionTokenizer(
                obs_dim=ssm.obs_dim,
                design_dim=ssm.design_dim,
                normalizer=ssm.normalizer,
            ),
            hidden_dim=args.proposal_encoder_hidden,
            pooling_dim=args.proposal_encoder_pooling,
            rngs=rngs,
        )
        head = FlowProposalHead(
            in_dim=encoder.dim,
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
        proposal = PoolingProposal(encoder=encoder, head=head)
        kernel = create_kernel(
            proposal=proposal,
            num_moves=args.num_mcmc_moves,
        )
    env = create_linear_bamdp(
        kernel=kernel,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    clone = create_linear_bamdp(
        kernel=create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=args.custom_rwmh_scale),
            num_moves=args.num_mcmc_moves,
        ),
        num_particles=args.num_eval_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    encoder = PoolingEncoder(
        tokenizer=TransitionTokenizer(
            obs_dim=env.obs_dim,
            design_dim=env.design_dim,
            normalizer=env.normalizer,
        ),
        hidden_dim=args.policy_encoder_hidden,
        pooling_dim=args.policy_encoder_pooling,
        rngs=rngs,
    )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.policy_encoder_pooling + env.obs_dim + env.design_dim,
        hidden_dim=args.policy_head_hidden,
        output_dim=env.design_dim,
        init_log_std=args.policy_init_log_std,
        min_log_std=args.policy_min_log_std,
        max_log_std=args.policy_max_log_std,
        rngs=rngs,
    )
    policy = GaussPoolingPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
    )

    def evaluation_callback(epoch, diagnostics):
        history, _, log_evidence, _, _ = smc_for_bamdp(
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

        kernel_loss = float("nan")
        move_acceptance = float("nan")
        if diagnostics is not None:
            kernel_loss = float(jnp.mean(diagnostics["kernel_losses"]))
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
    policy = policy_gradient(
        rng_key=sub_key,
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=args.alpha,
        slew_rate=args.slew_rate,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_history_particles,
        ess_threshold=args.ess_threshold,
        num_epochs=args.num_epochs,
        policy_batch_size=args.policy_batch_size,
        policy_learning_rate=args.policy_learning_rate,
        proposal_learning_rate=args.proposal_learning_rate,
        proposal_batch_size=args.proposal_batch_size,
        max_gradient_norm=args.max_gradient_norm,
        evaluation_callback=evaluation_callback,
    )
    print("\nTraining complete.")

    if args.no_plot:
        return

    outcomes = []
    designs = []
    for seed in range(args.seed, args.seed + 10):
        history, _, _, _, _ = smc_for_bamdp(
            rng_key=random.PRNGKey(seed),
            policy=policy,
            dynamics=clone.dynamics,
            reward_fn=clone.reward_fn,
            alpha=args.alpha,
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=args.num_time_steps,
            num_particles=1,
            ess_threshold=0.0,
            stochastic=False,
        )
        outcomes.append(history.particles.observations[:, 0])
        designs.append(history.particles.designs[1:, 0])

    outcomes = jnp.stack(outcomes)
    designs = jnp.stack(designs)

    fig, axes = plt.subplots(
        env.obs_dim + env.design_dim,
        1,
        figsize=(8, 7),
        sharex=True,
    )
    for index in range(env.obs_dim):
        axes[index].plot(outcomes[:, :, index].T, alpha=0.7)
        axes[index].set_ylabel(f"outcome[{index}]")
        axes[index].grid(True)
    for index in range(env.design_dim):
        axis = axes[env.obs_dim + index]
        axis.plot(designs[:, :, index].T, alpha=0.7)
        axis.set_ylabel(f"design[{index}]")
        axis.grid(True)

    axes[-1].set_xlabel("time step")
    fig.suptitle("Learned policy trajectories across 10 seeds")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
