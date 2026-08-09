"""Estimate a location-finding policy's sPCE under model misspecification.

By default, the policy is loaded from a checkpoint produced by
``bamdp_location_pooling.py`` with its default policy architecture.  Passing
``--policy-type random`` evaluates an independent uniform policy instead and
does not require a checkpoint.  The prior-contrastive estimate uses the same
policy rollout for its positive parameter and all prior contrasts.  Only the
requested deployment exponent is reported; use ``--exponent 2`` for the
matched trained model.
For a trained policy, the script also reports the log density assigned to the
true parameter by the alpha-tilted posterior after each generated trajectory.
Under misspecification, this posterior uses the trained exponent (2) while
the trajectory is generated with ``--exponent``.
"""

import argparse
from pathlib import Path

from distrax import Block
from flax import nnx
from jax import random
import jax.numpy as jnp

from robayesed.envs import create_location_ssm
from robayesed.evaluation import robust_posterior_log_score
from robayesed.evaluation import spce
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.policy import UniformPoolingPolicy
from robayesed.utils import load_module_state


_TRAINED_EXPONENT = 2.0
_TRAINED_ALPHA = 0.995


def make_policy(seed: int) -> GaussPoolingPolicy:
    """Recreate the default pooling policy used by the location RSAC example."""
    ssm = create_location_ssm()
    rngs = nnx.Rngs(seed)
    return GaussPoolingPolicy(
        encoder=PoolingEncoder(
            tokenizer=PairTokenizer(
                obs_dim=ssm.obs_dim,
                design_dim=ssm.design_dim,
                normalizer=ssm.normalizer,
            ),
            hidden_dim=(128, 128),
            pooling_dim=64,
            rngs=rngs,
        ),
        decoder=MultiHeadGaussDecoder(
            input_dim=64 + ssm.obs_dim + ssm.design_dim,
            hidden_dim=(128, 128),
            output_dim=ssm.design_dim,
            init_log_std=-0.5,
            min_log_std=-20.0,
            max_log_std=0.0,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )


def make_random_policy() -> UniformPoolingPolicy:
    """Create an independent uniform policy over the valid design range."""
    ssm = create_location_ssm()
    return UniformPoolingPolicy(
        low=-jnp.ones(ssm.design_dim),
        high=jnp.ones(ssm.design_dim),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-type",
        choices=("trained", "random"),
        default="trained",
        help="Evaluate the saved trained policy or an independent uniform random policy.",
    )
    parser.add_argument(
        "--policy-checkpoint",
        type=Path,
        help="Checkpoint for the trained policy; not needed for --policy-type random.",
    )
    parser.add_argument(
        "--exponent",
        "--true-exponent",
        dest="exponent",
        type=float,
        required=True,
        help="Distance exponent for the data-generating deployment model.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-episodes", type=int, default=512)
    parser.add_argument(
        "--num-prior-samples",
        type=int,
        default=512,
        help=(
            "Number of prior samples used for the sPCE contrasts and the "
            "robust-posterior normalizer."
        ),
    )
    parser.add_argument("--num-time-steps", type=int, default=30)
    parser.add_argument(
        "--alpha",
        type=float,
        default=_TRAINED_ALPHA,
        help="Robustness parameter used by the trained alpha-tilted posterior.",
    )
    args = parser.parse_args()

    if args.policy_type == "trained" and args.policy_checkpoint is None:
        parser.error("--policy-checkpoint is required when --policy-type is trained")
    if args.policy_checkpoint is not None and not args.policy_checkpoint.is_file():
        parser.error(f"Policy checkpoint does not exist: {args.policy_checkpoint}")
    if args.exponent <= 0.0:
        parser.error("--exponent must be positive")
    if args.alpha <= 0.0:
        parser.error("--alpha must be positive")
    if args.num_episodes < 2:
        parser.error("--num-episodes must be at least 2 to estimate a standard error")
    if args.num_prior_samples < 2:
        parser.error("--num-prior-samples must be at least 2")
    if args.num_time_steps < 1:
        parser.error("--num-time-steps must be positive")

    if args.policy_type == "trained":
        policy = make_policy(args.seed)
        load_module_state(args.policy_checkpoint, policy)
    else:
        policy = make_random_policy()

    deployment_estimate, deployment_error = spce(
        random.key(args.seed),
        create_location_ssm(exponent=args.exponent),
        policy,
        num_episodes=args.num_episodes,
        num_prior_samples=args.num_prior_samples,
        num_time_steps=args.num_time_steps,
    )
    print(
        f"{args.policy_type} policy, exponent ({args.exponent:g}): "
        f"sPCE = {float(deployment_estimate):.6f} ± {float(deployment_error):.6f}"
    )

    if args.policy_type == "trained":
        posterior_task = create_location_ssm(exponent=_TRAINED_EXPONENT)
        deployment_score, deployment_score_error = robust_posterior_log_score(
            random.key(args.seed + 1),
            posterior_task,
            create_location_ssm(exponent=args.exponent),
            policy,
            alpha=args.alpha,
            num_episodes=args.num_episodes,
            num_prior_samples=args.num_prior_samples,
            num_time_steps=args.num_time_steps,
        )
        print(
            f"{args.policy_type} policy, exponent ({args.exponent:g}): "
            f"robust posterior log score under trained model (alpha {args.alpha:g}) = "
            f"{float(deployment_score):.6f} ± {float(deployment_score_error):.6f}"
        )


if __name__ == "__main__":
    main()
