"""Train a linear prior-contamination policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import wandb
from flax import nnx
from jax import random

from experiments.shared.artifacts import get_unique_identifier
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.config import RSACConfig
from experiments.shared.config import checkpoint_values
from experiments.shared.config import resolved_config
from experiments.shared.monitoring import objective_value
from experiments.shared.monitoring import record_event
from experiments.shared.networks import build_critics
from experiments.shared.networks import critic_settings
from experiments.studies.linear_prior_contamination.study import DEFAULT_PRIOR_MEAN
from experiments.studies.linear_prior_contamination.study import DEFAULT_PRIOR_STD
from experiments.studies.linear_prior_contamination.study import PriorStd
from experiments.studies.linear_prior_contamination.study import build_policy
from experiments.studies.linear_prior_contamination.study import create_env
from experiments.studies.linear_prior_contamination.study import load_config
from experiments.studies.linear_prior_contamination.study import normalize_prior_std
from experiments.studies.linear_prior_contamination.study import prior_std_vector
from experiments.studies.linear_prior_contamination.study import read_config
from robayesed.bamdp import actor_critic
from robayesed.bamdp import smc_for_bamdp
from robayesed.policy import GaussPoolingPolicy
from robayesed.utils import format_metrics
from robayesed.utils import save_module_state


def _completed_run_matches(
    output_dir: Path,
    *,
    config: dict[str, Any],
    method: str,
    alpha: float,
    seed: int,
    prior_mean: tuple[float, float, float],
    prior_std: PriorStd,
    contamination_weight: float | None,
    contamination_mean: tuple[float, float, float] | None,
    contamination_std: PriorStd | None,
) -> bool:
    """Return whether a completed deterministic directory matches this task."""
    if not (output_dir / "_SUCCESS").is_file():
        return False
    result_path = output_dir / "results.json"
    if not result_path.is_file():
        raise RuntimeError(f"completed run is missing results.json: {output_dir}")
    recorded = json.loads(result_path.read_text())["config"]
    expected = {
        "method": method,
        "alpha": alpha,
        "seed": seed,
        "training_prior_mean": list(prior_mean),
        "training_prior_std": list(prior_std_vector(prior_std)),
        "config_sha256": config["config_sha256"],
        "contamination_weight": contamination_weight,
        "contamination_mean": list(contamination_mean) if contamination_mean is not None else None,
        "contamination_std": (list(prior_std_vector(contamination_std)) if contamination_std is not None else None),
    }
    mismatches = {
        name: {"expected": value, "recorded": recorded.get(name)}
        for name, value in expected.items()
        if recorded.get(name) != value
    }
    if mismatches:
        raise RuntimeError(f"completed run fingerprint mismatch at {output_dir}: {mismatches}")
    return True


def build_agent(config: RSACConfig, env):
    """Initialize policy then critics from the same deterministic RNG stream."""
    rngs = nnx.Rngs(config.run["seed"])
    policy = build_policy(config, env, rngs=rngs)
    critics = build_critics(critic_settings(config.critic, prefix="critic_"), env, tokenizer="transition", rngs=rngs)
    return policy, critics, nnx.clone(critics)


def train_policy(
    config: RSACConfig,
    *,
    prior_std: PriorStd = DEFAULT_PRIOR_STD,
    prior_mean: tuple[float, float, float] = DEFAULT_PRIOR_MEAN,
    contamination_weight: float | None = None,
    contamination_mean: tuple[float, float, float] | None = None,
    contamination_std: PriorStd | None = None,
    output_dir: Path | None = None,
) -> tuple[GaussPoolingPolicy, Path, dict[str, Any]]:
    """Train and save one nominal, robust, or DGP-aware policy."""
    prior_std = normalize_prior_std(prior_std)
    std_vector = prior_std_vector(prior_std)
    prior_contamination_requested = any(
        (value is not None for value in (contamination_weight, contamination_mean, contamination_std))
    )
    if contamination_weight is not None:
        if config.run["alpha"] != 1.0 or config.run["method"] != "oracle":
            raise ValueError("mixture-prior training is supported only for alpha=1 oracle policies")
        if contamination_mean is None or contamination_std is None:
            raise ValueError("contamination_mean and contamination_std are required for a mixture prior")
        contamination_std = normalize_prior_std(contamination_std)
        if not 0.0 < contamination_weight < 1.0:
            raise ValueError("contamination_weight must lie strictly between zero and one")
    elif prior_contamination_requested:
        raise ValueError("contamination_weight is required with contamination_mean and contamination_std")
    prior_mean_label = ""
    if prior_mean != DEFAULT_PRIOR_MEAN:
        prior_mean_label = "-priormean" + "_".join((f"{value:g}" for value in prior_mean))
    prior_std_label = "_".join((f"{value:g}" for value in std_vector))
    prior_mixture_label = "" if contamination_weight is None else f"-mixture{contamination_weight:g}"
    label = f"{config.run['method']}-alpha{config.run['alpha']:g}-priorstd{prior_std_label}{prior_mean_label}-seed{config.run['seed']}"
    label += prior_mixture_label
    final_run_dir = (
        output_dir.resolve()
        if output_dir is not None
        else (Path(config.experiment["output_root"]) / f"{label}{get_unique_identifier()}").resolve()
    )
    if final_run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run directory: {final_run_dir}")
    final_run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir = final_run_dir.with_name(f".{final_run_dir.name}.attempt-{uuid.uuid4().hex[:8]}")
    run_dir.mkdir()
    write_run_manifest(
        run_dir,
        resolved_config(config),
        seed_convention="training=PRNGKey(seed); monitoring=PRNGKey(seed+10000), reused",
    )
    logged_config = {
        **checkpoint_values(config),
        "training_prior_std": list(std_vector),
        "training_prior_mean": list(prior_mean),
        "contamination_weight": contamination_weight,
        "contamination_mean": list(contamination_mean) if contamination_mean is not None else None,
        "contamination_std": list(prior_std_vector(contamination_std)) if contamination_std is not None else None,
    }
    wandb_run = None
    if config.logging["use_wandb"]:
        wandb_run = wandb.init(
            entity=config.logging["wandb_entity"],
            project=config.logging["wandb_project"],
            group=config.logging["wandb_group"],
            name=label,
            job_type=config.run["method"],
            config=logged_config,
            dir=run_dir.resolve(),
            mode=config.logging["wandb_mode"],
        )
    train_env = create_env(
        prior_std=prior_std,
        prior_mean=prior_mean,
        contamination_weight=contamination_weight,
        contamination_mean=contamination_mean,
        contamination_std=contamination_std,
        num_belief_particles=config.ibis["num_belief_particles"],
        belief_ess_threshold=config.ibis["belief_ess_threshold"],
        num_kernel_moves=config.ibis["num_kernel_moves"],
        rwmh_scale=config.ibis["rwmh_scale"],
    )
    eval_env = create_env(
        prior_std=prior_std,
        prior_mean=prior_mean,
        contamination_weight=contamination_weight,
        contamination_mean=contamination_mean,
        contamination_std=contamination_std,
        num_belief_particles=config.ibis["num_belief_particles"],
        belief_ess_threshold=config.ibis["belief_ess_threshold"],
        num_kernel_moves=config.ibis["num_kernel_moves"],
        rwmh_scale=config.ibis["rwmh_scale"],
    )
    train_env = train_env.with_objective(config.run.get("objective", "sibson"))
    eval_env = eval_env.with_objective(config.run.get("objective", "sibson"))
    policy, critics, targets = build_agent(config, train_env)
    learning_curve = []
    evaluation_key = random.PRNGKey(config.run["seed"] + 10000)

    def record_learning_progress(epoch: int) -> None:
        if epoch % config.callback["eval_every"] != 0 and epoch != config.optimization["num_learning_epochs"]:
            return
        history, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=evaluation_key,
            policy=policy,
            dynamics=eval_env.dynamics,
            reward_fn=eval_env.reward_fn,
            alpha=config.run["alpha"],
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=config.simulation["num_time_steps"],
            num_particles=config.callback["num_eval_history_particles"],
            ess_threshold=0.0,
            stochastic=True,
        )
        returns = jnp.sum(history.rewards, axis=0)
        J_alpha = objective_value(returns, log_evidence, config.run["alpha"])
        J_alpha.block_until_ready()
        metrics = {
            "run/seed": config.run["seed"],
            "run/method": config.run["method"],
            "run/alpha": config.run["alpha"],
            "run/prior_std_1": std_vector[0],
            "run/prior_std_2": std_vector[1],
            "run/prior_std_3": std_vector[2],
            "run/prior_mean_1": prior_mean[0],
            "run/prior_mean_2": prior_mean[1],
            "run/prior_mean_3": prior_mean[2],
            "run/contamination_weight": contamination_weight or 0.0,
            "eval/J_alpha": float(J_alpha),
            "eval/return_mean": float(jnp.mean(returns)),
            "eval/return_min": float(jnp.min(returns)),
            "eval/return_max": float(jnp.max(returns)),
            "policy/base_entropy": float(policy.entropy()),
            "time/epoch": epoch,
        }
        learning_curve.append(metrics)
        record_event(run_dir, "evaluation", epoch, metrics)
        print(format_metrics(metrics), flush=True)
        if wandb_run is not None:
            wandb_run.log(metrics, step=epoch)

    def record_training_metrics(epoch: int, values: dict) -> None:
        metrics = {}
        actor_updates = values.get("policy/updated")
        for name, values_for_metric in values.items():
            if (name.startswith("policy/") and name != "policy/updated") or name == "entropy/loss":
                if actor_updates is None or not bool(jnp.any(actor_updates)):
                    continue
                values_for_metric = values_for_metric[actor_updates]
            metrics[name] = float(jnp.mean(values_for_metric.astype(jnp.float32)))
        record_event(run_dir, "training", epoch, metrics)
        if wandb_run is not None:
            wandb_run.log(metrics, step=epoch, commit=False)

    started = time.perf_counter()
    actor_critic(
        rng_key=random.PRNGKey(config.run["seed"]),
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=train_env.dynamics,
        reward_fn=train_env.reward_fn,
        alpha=config.run["alpha"],
        discount=config.optimization["discount"],
        slew_rate=config.optimization["slew_rate"],
        entropy_init_mult=config.entropy["entropy_init_mult"],
        num_time_steps=config.simulation["num_time_steps"],
        num_sim_envs=config.simulation["num_sim_envs"],
        max_buffer_size=config.replay["max_buffer_size"],
        min_buffer_size=config.replay["min_buffer_size"],
        num_learning_epochs=config.optimization["num_learning_epochs"],
        num_shared_updates=config.optimization["num_shared_updates"],
        shared_batch_size=config.optimization["shared_batch_size"],
        num_design_samples=config.replay["num_design_samples"],
        policy_learning_rate=config.optimization["policy_learning_rate"],
        num_critic_warmup_epochs=config.optimization.get("num_critic_warmup_epochs", 0),
        policy_update_interval=config.optimization.get("policy_update_interval", 1),
        critic_learning_rate=config.optimization["critic_learning_rate"],
        polyak_learning_rate=config.optimization["polyak_learning_rate"],
        entropy_learning_rate=config.entropy["entropy_learning_rate"] or None,
        entropy_decay_rate=config.entropy["entropy_decay_rate"],
        max_gradient_norm=config.optimization["max_gradient_norm"],
        evaluation_callback=record_learning_progress,
        metrics_callback=record_training_metrics,
    )
    training_seconds = time.perf_counter() - started
    result = {"config": logged_config, "training_seconds": training_seconds, "learning_curve": learning_curve}
    wandb_finished = False
    try:
        save_module_state(run_dir / "policy.pkl", policy)
        (run_dir / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        if wandb_run is not None:
            wandb_run.summary["training_seconds"] = training_seconds
            wandb_run.finish()
            wandb_finished = True
        mark_complete(run_dir, required=("policy.pkl", "results.json", "resolved_config.json", "manifest.json"))
        os.replace(run_dir, final_run_dir)
    except BaseException:
        if wandb_run is not None and (not wandb_finished):
            wandb_run.finish(exit_code=1)
        raise
    print(f"Saved run to {final_run_dir}", flush=True)
    return (policy, final_run_dir, result)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        dest="config_path",
        type=Path,
        default=Path(__file__).with_name("config.toml"),
        help="shared study configuration",
    )
    parser.add_argument("--method", choices=("nominal", "robust", "oracle"), default="nominal")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--prior-std",
        type=float,
        nargs="+",
        default=None,
        metavar="STD",
        help="one shared or three marginal prior standard deviations",
    )
    parser.add_argument(
        "--prior-mean",
        type=float,
        nargs=3,
        metavar=("THETA_1", "THETA_2", "THETA_3"),
        default=None,
    )
    parser.add_argument("--contamination-weight", type=float)
    parser.add_argument("--contamination-mean", type=float, nargs=3)
    parser.add_argument("--contamination-std", type=float, nargs="+")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    config_path = args.config_path
    source = read_config(config_path)
    config = load_config(config_path)
    seed = args.seed if args.seed is not None else config.experiment["seeds"][0]
    if seed not in config.experiment["seeds"]:
        parser.error("seed is not configured")
    config.run["seed"] = seed
    config.run["method"] = args.method
    config.run["alpha"] = args.alpha
    config.run["config_path"] = str(config_path.expanduser().resolve())
    config.run["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    prior_std = normalize_prior_std(args.prior_std if args.prior_std is not None else config.prior["std"])
    prior_mean = tuple(args.prior_mean if args.prior_mean is not None else config.prior["mean"])
    contamination_mean = tuple(args.contamination_mean) if args.contamination_mean is not None else None
    contamination_std = normalize_prior_std(args.contamination_std) if args.contamination_std is not None else None
    if args.contamination_weight is not None:
        if contamination_mean is None:
            contamination_mean = tuple(source["truth"]["contamination_mean"])
        if contamination_std is None:
            contamination_std = normalize_prior_std(source["truth"]["contamination_std"])
    prior_contamination_requested = any(
        value is not None for value in (args.contamination_weight, contamination_mean, contamination_std)
    )
    if args.contamination_weight is not None and (args.method != "oracle" or args.alpha != 1.0):
        parser.error("--contamination-weight requires --method oracle and --alpha 1")
    if args.method == "oracle" and args.contamination_weight is None:
        parser.error("--method oracle requires --contamination-weight")
    if args.contamination_weight is None and prior_contamination_requested:
        parser.error("--contamination-mean and --contamination-std require --contamination-weight")
    output_dir = args.output_dir.expanduser() if args.output_dir is not None else None
    if output_dir is not None and _completed_run_matches(
        output_dir,
        config=checkpoint_values(config),
        method=args.method,
        alpha=args.alpha,
        seed=int(config.run["seed"]),
        prior_mean=prior_mean,
        prior_std=prior_std,
        contamination_weight=args.contamination_weight,
        contamination_mean=contamination_mean,
        contamination_std=contamination_std,
    ):
        print(f"Reusing completed run at {output_dir.resolve()}", flush=True)
        return output_dir.resolve()
    _, run_dir, _ = train_policy(
        config,
        prior_std=prior_std,
        prior_mean=prior_mean,
        contamination_weight=args.contamination_weight,
        contamination_mean=contamination_mean,
        contamination_std=contamination_std,
        output_dir=output_dir,
    )
    return run_dir


if __name__ == "__main__":
    main()
