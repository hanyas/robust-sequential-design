"""Estimate a location-finding policy's sPCE under model misspecification.

By default, the policy is loaded from a checkpoint produced by
``bamdp_location_pooling.py`` with its default policy architecture.  Passing
``--policy-type random`` evaluates an independent uniform policy instead and
does not require a checkpoint.  The prior-contrastive estimate uses the same
policy rollout for its positive parameter and all prior contrasts.
"""

import argparse
from pathlib import Path

from distrax import Block
from flax import nnx
from jax import random
import jax.numpy as jnp

from robayesed.envs import create_location_ssm
from robayesed.evaluation import spce
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.policy import UniformPoolingPolicy
from robayesed.utils import load_module_state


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
        "--true-exponent",
        type=float,
        required=True,
        help="Distance exponent for the deployment model; it must differ from 2.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-episodes", type=int, default=512)
    parser.add_argument(
        "--num-prior-samples",
        type=int,
        default=512,
        help="Positive parameter plus this many minus one prior contrasts per rollout.",
    )
    parser.add_argument("--num-time-steps", type=int, default=30)
    args = parser.parse_args()

    if args.policy_type == "trained" and args.policy_checkpoint is None:
        parser.error("--policy-checkpoint is required when --policy-type is trained")
    if args.policy_checkpoint is not None and not args.policy_checkpoint.is_file():
        parser.error(f"Policy checkpoint does not exist: {args.policy_checkpoint}")
    if args.true_exponent <= 0.0:
        parser.error("--true-exponent must be positive")
    if args.true_exponent == 2.0:
        parser.error("--true-exponent must differ from the trained-model exponent 2")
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

    reference_estimate, reference_error = spce(
        random.PRNGKey(args.seed),
        create_location_ssm(exponent=2.0),
        policy,
        num_episodes=args.num_episodes,
        num_prior_samples=args.num_prior_samples,
        num_time_steps=args.num_time_steps,
    )
    deployment_estimate, deployment_error = spce(
        random.PRNGKey(args.seed + 1),
        create_location_ssm(exponent=args.true_exponent),
        policy,
        num_episodes=args.num_episodes,
        num_prior_samples=args.num_prior_samples,
        num_time_steps=args.num_time_steps,
    )

    print(
        f"{args.policy_type} policy, exponent (2): "
        f"sPCE = {float(reference_estimate):.6f} ± {float(reference_error):.6f}"
    )
    print(
        f"{args.policy_type} policy, exponent ({args.true_exponent:g}): "
        f"sPCE = {float(deployment_estimate):.6f} ± {float(deployment_error):.6f}"
    )


if __name__ == "__main__":
    main()
