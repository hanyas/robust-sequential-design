"""Estimate a location-finding policy's sPCE under noise-scale misspecification.

By default, the policy is loaded from a checkpoint produced by
``bamdp_location_pooling.py`` with its default policy architecture.  Passing
``--policy-type random`` evaluates an independent uniform policy instead and
does not require a checkpoint.  The deployment observation noise standard
deviation is ``r`` times the trained-model value, so ``r < 1`` tests
overestimated precision and ``r > 1`` tests increased measurement noise.

The prior-contrastive estimate uses the same policy rollout for its positive
parameter and all prior contrasts.  The reported KL divergence is

.. math::

    D_{\\mathrm{KL}}(q\\|p_0) = \\frac{1}{2}(r^2 - 1 - \\log r^2).
"""

import argparse
import math
from pathlib import Path

import jax.numpy as jnp
from distrax import Block
from flax import nnx
from jax import random

from robayesed.envs import create_location_ssm
from robayesed.evaluation import estimate_spce
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.policy import UniformPoolingPolicy
from robayesed.utils import load_module_state

_TRAINED_NOISE_SCALE = 0.5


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


def noise_scale_kl_divergence(noise_ratio: float) -> float:
    """Return ``D_KL(N(m, (r sigma)^2) || N(m, sigma^2))``."""
    if noise_ratio <= 0.0:
        raise ValueError("noise_ratio must be positive")
    return 0.5 * (noise_ratio**2 - 1.0 - math.log(noise_ratio**2))


def main() -> None:
    """Evaluate a trained or random policy under noise misspecification."""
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
        "--true-noise-ratio",
        "--noise-ratio",
        dest="true_noise_ratio",
        type=float,
        required=True,
        help=(
            "Deployment noise standard deviation divided by the trained-model " "value; use a value below or above 1."
        ),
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
    policy_checkpoint: Path | None = args.policy_checkpoint

    if args.policy_type == "trained" and policy_checkpoint is None:
        parser.error("--policy-checkpoint is required when --policy-type is trained")
    if policy_checkpoint is not None and not policy_checkpoint.is_file():
        parser.error(f"Policy checkpoint does not exist: {policy_checkpoint}")
    if args.true_noise_ratio <= 0.0:
        parser.error("--true-noise-ratio must be positive")
    if args.true_noise_ratio == 1.0:
        parser.error("--true-noise-ratio must differ from the trained-model value 1")
    if args.num_episodes < 2:
        parser.error("--num-episodes must be at least 2 to estimate a standard error")
    if args.num_prior_samples < 2:
        parser.error("--num-prior-samples must be at least 2")
    if args.num_time_steps < 1:
        parser.error("--num-time-steps must be positive")

    if args.policy_type == "trained":
        policy = make_policy(args.seed)
        if policy_checkpoint is None:
            raise RuntimeError("validated policy checkpoint is missing")
        load_module_state(policy_checkpoint, policy)
    else:
        policy = make_random_policy()

    reference_ssm = create_location_ssm(noise_scale=_TRAINED_NOISE_SCALE)
    reference_spce = estimate_spce(
        rng_key=random.PRNGKey(args.seed),
        likelihood=reference_ssm.likelihood,
        prior=reference_ssm.prior,
        policy=policy,
        num_trajectories=args.num_episodes,
        num_parameter_samples=args.num_prior_samples,
        num_time_steps=args.num_time_steps,
    )
    deployment_noise_scale = _TRAINED_NOISE_SCALE * args.true_noise_ratio
    deployment_ssm = create_location_ssm(noise_scale=deployment_noise_scale)
    deployment_spce = estimate_spce(
        rng_key=random.PRNGKey(args.seed + 1),
        likelihood=deployment_ssm.likelihood,
        prior=deployment_ssm.prior,
        policy=policy,
        num_trajectories=args.num_episodes,
        num_parameter_samples=args.num_prior_samples,
        num_time_steps=args.num_time_steps,
    )

    print(f"{args.policy_type} policy, noise ratio (1): sPCE = {float(reference_spce):.6f}")
    print(
        f"{args.policy_type} policy, noise ratio ({args.true_noise_ratio:g}, "
        f"scale {deployment_noise_scale:g}), "
        f"KL(q||p0) = {noise_scale_kl_divergence(args.true_noise_ratio):.6f}: "
        f"sPCE = {float(deployment_spce):.6f}"
    )


if __name__ == "__main__":
    main()
