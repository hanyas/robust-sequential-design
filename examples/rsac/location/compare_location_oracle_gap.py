"""Measure the true-model sPCE oracle gap for location-finding policies.

For every candidate run below ``--runs-root``, this script evaluates both its
policy and a fixed nominal policy under the candidate's own (exponent,
noise-scale) deployment model.  The reported gap is

    sPCE_v(policy trained for v) - sPCE_v(nominal policy trained for v0).

The two estimates use common random numbers and are compared rollout by
rollout, so ``gap_se`` and the 95% interval quantify Monte Carlo uncertainty
of the gap directly.  Positive gaps favour retraining for that configuration.
"""

import argparse
import csv
import math
import re
import shlex
from pathlib import Path

import jax.numpy as jnp
from distrax import Block
from flax import nnx
from jax import random

from robayesed.envs import create_location_ssm
from robayesed.evaluation import sample_spce_utilities
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.utils import load_module_state


def make_policy(seed: int) -> GaussPoolingPolicy:
    """Recreate the default pooling-policy architecture used for training."""
    ssm = create_location_ssm()
    return GaussPoolingPolicy(
        encoder=PoolingEncoder(
            tokenizer=PairTokenizer(
                obs_dim=ssm.obs_dim,
                design_dim=ssm.design_dim,
                normalizer=ssm.normalizer,
            ),
            hidden_dim=(128, 128),
            pooling_dim=64,
            rngs=nnx.Rngs(seed),
        ),
        decoder=MultiHeadGaussDecoder(
            input_dim=64 + ssm.obs_dim + ssm.design_dim,
            hidden_dim=(128, 128),
            output_dim=ssm.design_dim,
            init_log_std=-0.5,
            min_log_std=-20.0,
            max_log_std=0.0,
            rngs=nnx.Rngs(seed),
        ),
        bijector=Block(Tanh(), ndims=1),
    )


def option_from_command(command_path: Path, option: str) -> float:
    """Read one numeric option from the reproducibility ``command.sh`` file."""
    tokens = shlex.split(command_path.read_text())
    try:
        return float(tokens[tokens.index(option) + 1])
    except (ValueError, IndexError) as error:
        raise ValueError(f"Could not read {option} from {command_path}") from error


def run_config(run_dir: Path) -> tuple[float, float]:
    command_path = run_dir / "command.sh"
    if not command_path.is_file():
        raise ValueError(f"Missing {command_path}")
    return (
        option_from_command(command_path, "--exponent"),
        option_from_command(command_path, "--noise-scale"),
    )


def checkpoint_for_run(run_dir: Path) -> Path:
    checkpoints = sorted(run_dir.glob("**/policy.pkl"), key=lambda path: path.stat().st_mtime)
    if len(checkpoints) != 1:
        raise ValueError(f"Expected exactly one policy.pkl below {run_dir}, found {len(checkpoints)}")
    return checkpoints[0]


def safe_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.name)


def evaluate_gap(
    reference_checkpoint: Path,
    candidate_checkpoint: Path,
    *,
    exponent: float,
    noise_scale: float,
    seed: int,
    num_episodes: int,
    num_prior_samples: int,
    num_time_steps: int,
) -> dict[str, float]:
    ssm = create_location_ssm(exponent=exponent, noise_scale=noise_scale)
    reference_policy = make_policy(seed)
    load_module_state(reference_checkpoint, reference_policy)
    candidate_policy = make_policy(seed + 1)
    load_module_state(candidate_checkpoint, candidate_policy)

    # Each policy sees the same parameter/contrast draws and random-number
    # streams.  Its own actions still determine its trajectory.
    evaluation_key = random.key(seed + 2)
    reference_utilities = sample_spce_utilities(
        rng_key=evaluation_key,
        likelihood=ssm.likelihood,
        prior=ssm.prior,
        policy=reference_policy,
        num_trajectories=num_episodes,
        num_parameter_samples=num_prior_samples,
        num_time_steps=num_time_steps,
    )
    candidate_utilities = sample_spce_utilities(
        rng_key=evaluation_key,
        likelihood=ssm.likelihood,
        prior=ssm.prior,
        policy=candidate_policy,
        num_trajectories=num_episodes,
        num_parameter_samples=num_prior_samples,
        num_time_steps=num_time_steps,
    )
    differences = candidate_utilities - reference_utilities
    gap = float(jnp.mean(differences))
    gap_se = float(jnp.std(differences, ddof=1) / jnp.sqrt(num_episodes))
    return {
        "reference_spce": float(jnp.mean(reference_utilities)),
        "oracle_spce": float(jnp.mean(candidate_utilities)),
        "gap": gap,
        "gap_se": gap_se,
        "gap_ci95_low": gap - 1.96 * gap_se,
        "gap_ci95_high": gap + 1.96 * gap_se,
        "gap_z": gap / gap_se if gap_se > 0.0 else math.inf,
        "gap_p_two_sided": math.erfc(abs(gap / gap_se) / math.sqrt(2.0)) if gap_se > 0.0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-glob", default="*location-pooling-0.9995-*")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-episodes", type=int, default=2048)
    parser.add_argument("--num-prior-samples", type=int, default=512)
    parser.add_argument("--num-time-steps", type=int, default=10)
    args = parser.parse_args()

    if args.num_episodes < 2 or args.num_prior_samples < 2 or args.num_time_steps < 1:
        parser.error("need at least 2 episodes/prior samples and 1 time step")
    reference_run = args.reference_run.resolve()
    reference_checkpoint = checkpoint_for_run(reference_run)
    candidates = sorted(path.resolve() for path in args.runs_root.glob(args.run_glob) if path.is_dir())
    candidates = [path for path in candidates if path != reference_run]
    if not candidates:
        parser.error("No candidate runs matched --run-glob after excluding --reference-run")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_run",
        "exponent",
        "noise_scale",
        "reference_spce",
        "oracle_spce",
        "gap",
        "gap_se",
        "gap_ci95_low",
        "gap_ci95_high",
        "gap_z",
        "gap_p_two_sided",
    ]
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for index, run_dir in enumerate(candidates):
            try:
                exponent, noise_scale = run_config(run_dir)
                result = evaluate_gap(
                    reference_checkpoint,
                    checkpoint_for_run(run_dir),
                    exponent=exponent,
                    noise_scale=noise_scale,
                    seed=args.seed + 10_000 * index,
                    num_episodes=args.num_episodes,
                    num_prior_samples=args.num_prior_samples,
                    num_time_steps=args.num_time_steps,
                )
            except (OSError, ValueError) as error:
                print(f"Skipping {run_dir}: {error}")
                continue
            row = {
                "candidate_run": run_dir.name,
                "exponent": exponent,
                "noise_scale": noise_scale,
                **result,
            }
            writer.writerow(row)
            output_file.flush()
            print(
                f"{safe_name(run_dir)}: gap = {result['gap']:.6f} "
                f"(95% CI [{result['gap_ci95_low']:.6f}, {result['gap_ci95_high']:.6f}])"
            )


if __name__ == "__main__":
    main()
