"""Train one linear-design policy using Kalman or IBIS belief updates."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import jax.numpy as jnp
import wandb
from jax import random

from experiments.shared.artifacts import get_unique_identifier
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.config import read_toml
from experiments.shared.monitoring import objective_value
from experiments.shared.monitoring import record_event
from experiments.studies.linear_inference_comparison.study import build_policy
from experiments.studies.linear_inference_comparison.study import create_evaluation_env
from experiments.studies.linear_inference_comparison.study import create_training_env
from robayesed.bamdp import policy_gradient
from robayesed.bamdp import smc_for_bamdp
from robayesed.utils import format_metrics
from robayesed.utils import save_module_state


def run_single_seed(config: dict, output_dir: Path | None = None) -> Path:
    identifier = get_unique_identifier()
    run_dir = (
        output_dir
        or Path(config["run"]["output_root"]) / f"{config['run']['backend']}-seed{config['run']['seed']}{identifier}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    if "wandb_group" not in config["logging"]:
        config["logging"]["wandb_group"] = f"linear-ibis-vs-kalman{identifier}"
    run_name = f"{config['run']['backend']}-seed{config['run']['seed']}"
    if config["run"]["backend"] == "ibis":
        run_name = f"ibis-p{config['simulation']['num_belief_particles']}-k{config['ibis']['num_kernel_moves']}-seed{config['run']['seed']}"
    wandb_run = None
    if config["logging"]["use_wandb"]:
        wandb_run = wandb.init(
            project=config["logging"]["wandb_project"],
            group=config["logging"]["wandb_group"],
            name=run_name,
            config=config,
            dir=run_dir.resolve(),
            mode=config["logging"]["wandb_mode"],
        )
    train_env = create_training_env(config)
    eval_env = create_evaluation_env(config)
    policy = build_policy(config, train_env)
    write_run_manifest(
        run_dir, config, seed_convention="training=PRNGKey(seed); monitoring=PRNGKey(seed+10000), reused"
    )
    learning_curve = []
    evaluation_key = random.PRNGKey(config["run"]["seed"] + 10000)

    def record_learning_progress(epoch, diagnostics):
        history, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=evaluation_key,
            policy=policy,
            dynamics=eval_env.dynamics,
            reward_fn=eval_env.reward_fn,
            alpha=config["robustness"]["alpha"],
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=config["simulation"]["num_time_steps"],
            num_particles=config["simulation"]["num_eval_history_particles"],
            ess_threshold=0.0,
            stochastic=True,
        )
        J_alpha = objective_value(jnp.sum(history.rewards, axis=0), log_evidence, config["robustness"]["alpha"])
        J_alpha.block_until_ready()
        move_acceptance = None
        if diagnostics is not None:
            value = float(jnp.nanmean(diagnostics["belief_info"].move_acceptance))
            if math.isfinite(value):
                move_acceptance = value
        returns = jnp.sum(history.rewards, axis=0)
        metrics = {
            "run/seed": config["run"]["seed"],
            "run/backend": config["run"]["backend"],
            "run/belief_particles": config["simulation"]["num_belief_particles"],
            "run/kernel_moves": config["ibis"]["num_kernel_moves"],
            "eval/J_alpha": float(J_alpha),
            "eval/return_mean": float(jnp.mean(returns)),
            "eval/return_min": float(jnp.min(returns)),
            "eval/return_max": float(jnp.max(returns)),
            "policy/base_entropy": float(policy.entropy()),
            "belief/move_accept": move_acceptance,
            "time/epoch": epoch,
        }
        learning_curve.append(metrics)
        record_event(run_dir, "evaluation", epoch, metrics)
        print(format_metrics(metrics), flush=True)
        if wandb_run is not None:
            wandb_run.log(metrics, step=epoch)

    started = time.perf_counter()
    policy_gradient(
        rng_key=random.PRNGKey(config["run"]["seed"]),
        policy=policy,
        dynamics=train_env.dynamics,
        reward_fn=train_env.reward_fn,
        alpha=config["robustness"]["alpha"],
        slew_rate=config["optimization"]["slew_rate"],
        entropy_mult=config["optimization"]["entropy_mult"],
        num_time_steps=config["simulation"]["num_time_steps"],
        num_particles=config["simulation"]["num_history_particles"],
        ess_threshold=config["optimization"]["history_ess_threshold"],
        num_epochs=config["optimization"]["num_epochs"],
        policy_batch_size=config["optimization"]["policy_batch_size"],
        policy_learning_rate=config["optimization"]["policy_learning_rate"],
        max_gradient_norm=config["optimization"]["max_gradient_norm"],
        evaluation_callback=record_learning_progress,
    )
    training_seconds = time.perf_counter() - started
    results = {"config": config, "training_seconds": training_seconds, "learning_curve": learning_curve}
    save_module_state(run_dir / "policy.pkl", policy)
    write_json(run_dir / "results.json", results)
    if wandb_run is not None:
        wandb_run.summary["training_seconds"] = training_seconds
        wandb_run.finish()
    mark_complete(run_dir, required=("policy.pkl", "results.json", "resolved_config.json", "manifest.json"))
    print(f"Saved run to {run_dir}", flush=True)
    return run_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--backend", choices=("kalman", "ibis"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-belief-particles", type=int)
    parser.add_argument("--num-kernel-moves", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--wandb-group")
    args = parser.parse_args(argv)
    config = read_toml(args.config)
    if args.wandb_group is not None:
        config["logging"]["wandb_group"] = args.wandb_group
    for section, names in (
        ("run", ("backend", "seed")),
        ("simulation", ("num_belief_particles",)),
        ("ibis", ("num_kernel_moves",)),
    ):
        for name in names:
            value = getattr(args, name)
            if value is not None:
                config[section][name] = value
    return run_single_seed(config, args.output_dir)


if __name__ == "__main__":
    main()
