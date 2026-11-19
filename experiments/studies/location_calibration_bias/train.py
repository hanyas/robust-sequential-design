"""Train one location-calibration policy and record its provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx
from jax import random

from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.monitoring import objective_value
from experiments.shared.networks import build_critics
from experiments.shared.networks import critic_settings
from experiments.shared.provenance import capture_source_manifest
from experiments.studies.location_calibration_bias.study import DEFAULT_CONFIG
from experiments.studies.location_calibration_bias.study import SOURCE_MANIFEST
from experiments.studies.location_calibration_bias.study import PolicySpec
from experiments.studies.location_calibration_bias.study import build_policy
from experiments.studies.location_calibration_bias.study import configured_policy_specs
from experiments.studies.location_calibration_bias.study import create_env
from experiments.studies.location_calibration_bias.study import entropy_settings
from experiments.studies.location_calibration_bias.study import monitoring_settings
from experiments.studies.location_calibration_bias.study import override_bias
from experiments.studies.location_calibration_bias.study import read_config
from robayesed.bamdp import actor_critic
from robayesed.bamdp import smc_for_bamdp
from robayesed.utils import save_module_state


def training_kwargs(config: dict) -> dict:
    """Training arguments of ``actor_critic``, including the entropy settings.

    Args:
        config: dict
            Study configuration.

    Returns:
        dict
            The ``training`` section merged with ``entropy_settings``.
    """
    kwargs = dict(config["training"])
    if any(name.startswith("entropy_") for name in kwargs):
        raise ValueError("configure entropy only in the [entropy] section")
    kwargs.update(entropy_settings(config))
    return kwargs


def _save_checkpoint(
    directory: Path, policy, metadata: dict, *, source_manifest: dict | None = None, mark_success: bool = True
):
    """Write a policy snapshot and its metadata, optionally marking it complete."""
    directory.mkdir(parents=True, exist_ok=True)
    if source_manifest is not None:
        write_json(directory / SOURCE_MANIFEST, source_manifest)
    save_module_state(directory / "policy.pkl.tmp", policy)
    (directory / "policy.pkl.tmp").replace(directory / "policy.pkl")
    write_json(directory / "results.json", metadata)
    if mark_success:
        (directory / "_SUCCESS").write_text("complete\n")


def evaluate_learning_progress(config: dict, spec: PolicySpec, policy, env, evaluation_key) -> dict:
    """Estimate the entropy-free, undiscounted training-model objective for monitoring.

    Outer resampling is disabled so the return summaries refer to the same history samples.

    Args:
        config: dict
            Study configuration.
        spec: PolicySpec
            Policy being trained.
        policy
            Current policy.
        env
            Training-model environment.
        evaluation_key
            Random key, reused at every evaluation.

    Returns:
        dict
            Objective, return summaries, policy entropy and, after resampling, move acceptance.
    """
    callback, _ = monitoring_settings(config)
    history, _, log_evidence, _, belief_info = smc_for_bamdp(
        rng_key=evaluation_key,
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=spec.alpha,
        slew_rate=0.0,
        entropy_mult=0.0,
        num_time_steps=config["training"]["num_time_steps"],
        num_particles=callback["num_eval_history_particles"],
        ess_threshold=0.0,
        stochastic=True,
    )
    returns = jnp.sum(history.rewards, axis=0)
    objective = objective_value(returns, log_evidence, spec.alpha)
    metrics = {
        "eval/J_alpha": float(objective),
        "eval/return_mean": float(jnp.mean(returns)),
        "eval/return_min": float(jnp.min(returns)),
        "eval/return_max": float(jnp.max(returns)),
        "policy/base_entropy": float(policy.entropy()),
    }
    if bool(jnp.any(belief_info.resampled)):
        accepted = jnp.where(belief_info.resampled, belief_info.move_acceptance, 0.0)
        metrics["belief/move_accept"] = float(jnp.sum(accepted) / jnp.sum(belief_info.resampled))
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"non-finite objective evaluation: {metrics}")
    return metrics


def train_policy(config: dict, spec: PolicySpec, output_dir: Path | str) -> Path:
    """Train one policy and write its checkpoints, learning curve and provenance.

    Args:
        config: dict
            Study configuration.
        spec: PolicySpec
            Policy to train.
        output_dir: Path | str
            New run directory.

    Returns:
        Path
            The completed run directory.
    """
    output_dir = Path(output_dir)
    callback, logging = monitoring_settings(config)
    env = create_env(config, spec)
    eval_env = create_env(config, spec) if callback["eval_every"] else None
    kwargs = training_kwargs(config)
    checkpoint = config.get("checkpoint", {})
    interval = checkpoint.get("every_epochs", 250)
    report_interval = checkpoint.get("report_every_epochs", 100)
    if type(interval) is not int or interval < 0 or type(report_interval) is not int or report_interval < 1:
        raise ValueError("checkpoint.every_epochs must be nonnegative; report_every_epochs must be positive")
    rngs = nnx.Rngs(config["experiment"]["seed"])
    policy = build_policy(config, env, rngs=rngs)
    critics = build_critics(critic_settings(config["critic"]), env, rngs=rngs)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_run_manifest(
        output_dir,
        config,
        seed_convention="training=split(PRNGKey(seed))[1]; monitoring=fold_in(PRNGKey(seed),10000), reused",
    )
    source_manifest = capture_source_manifest()
    write_json(output_dir / SOURCE_MANIFEST, source_manifest)
    metadata = {
        **asdict(spec),
        "objective": config["experiment"].get("objective", "sibson"),
        "model_m": spec.train_model["smoothing"],
        "true_m": config["truth"].get("smoothing", 1e-4),
        "training_seed": config["experiment"]["seed"],
        "training_dgp": spec.train_model,
        "policy_input": "raw observation/design histories; no deployment belief updates",
        "config": config,
        "epoch": 0,
        "checkpoint_kind": "in_progress",
        "source_manifest": {
            "path": SOURCE_MANIFEST,
            "sha256": hashlib.sha256((output_dir / SOURCE_MANIFEST).read_bytes()).hexdigest(),
        },
    }
    metadata["monitoring"] = {
        "eval_every": callback["eval_every"],
        "num_eval_history_particles": callback["num_eval_history_particles"],
        "model": spec.train_model,
        "objective": "Undiscounted training-model J_alpha, without entropy or slew penalties; stochastic policy; no outer resampling.",
        "evaluation_key": "fold_in(PRNGKey(training_seed), 10000), reused at every evaluation epoch",
        "learning_curve_format": "Training and evaluation events share epoch/time/epoch; eval/J_alpha appears only on evaluation events.",
    }
    write_json(output_dir / "results.json", metadata)
    started = time.monotonic()
    wandb_run = None
    evaluation_epochs = []
    final_evaluation = None
    evaluation_key = random.fold_in(random.PRNGKey(config["experiment"]["seed"]), 10_000)
    try:
        if logging["use_wandb"]:
            import wandb

            wandb_run = wandb.init(
                entity=logging["wandb_entity"],
                project=logging["wandb_project"],
                group=logging["wandb_group"],
                name=f"location-{config['experiment'].get('objective', 'sibson')}-{spec.policy_id}-seed{config['experiment']['seed']}",
                job_type=spec.role,
                config={**config, "policy_spec": asdict(spec)},
                dir=str(output_dir.resolve()),
                mode=logging["wandb_mode"],
            )
            # Training and evaluation both emit an event at evaluation epochs.
            # A shared explicit x-axis keeps both, without reusing W&B log steps.
            wandb_run.define_metric("time/epoch")
            wandb_run.define_metric("*", step_metric="time/epoch")
            metadata["wandb"] = {
                "id": wandb_run.id,
                "name": wandb_run.name,
                "entity": wandb_run.entity,
                "project": wandb_run.project,
                "mode": logging["wandb_mode"],
                "version": wandb.__version__,
                "url": wandb_run.url if logging["wandb_mode"] == "online" else None,
            }
            write_json(output_dir / "results.json", metadata)
        print(json.dumps({"event": "training_started", "output_dir": str(output_dir), **asdict(spec)}), flush=True)
        with (output_dir / "learning_curve.jsonl").open("w") as stream:

            def emit(epoch, event, values):
                row = {
                    "event": event,
                    "policy_id": spec.policy_id,
                    "role": spec.role,
                    "policy_type": spec.role,
                    "alpha": spec.alpha,
                    "model_m": spec.train_model["smoothing"],
                    "true_m": config["truth"].get("smoothing", 1e-4),
                    "epoch": int(epoch),
                    "time/epoch": int(epoch),
                    "elapsed_seconds": time.monotonic() - started,
                    **values,
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                if wandb_run is not None:
                    wandb_run.log(row)
                if (
                    event == "evaluation"
                    or epoch == 1
                    or epoch % report_interval == 0
                    or epoch == config["training"]["num_learning_epochs"]
                ):
                    print(json.dumps(row), flush=True)
                return row

            def record_metrics(epoch, metrics):
                values = {key: float(jnp.mean(value)) for key, value in metrics.items()}
                if not all(math.isfinite(value) for value in values.values()):
                    raise FloatingPointError(f"non-finite training metrics at epoch {epoch}: {values}")
                emit(epoch, "training", values)
                if interval and epoch % interval == 0:
                    _save_checkpoint(
                        output_dir / "checkpoints" / f"epoch_{epoch:06d}",
                        policy,
                        {
                            **metadata,
                            "epoch": int(epoch),
                            "checkpoint_kind": "intermediate",
                            "training_seconds": time.monotonic() - started,
                        },
                        source_manifest=source_manifest,
                    )

            def record_learning_progress(epoch):
                nonlocal final_evaluation
                if epoch % callback["eval_every"] != 0 and epoch != config["training"]["num_learning_epochs"]:
                    return
                values = evaluate_learning_progress(config, spec, policy, eval_env, evaluation_key)
                final_evaluation = emit(epoch, "evaluation", values)
                evaluation_epochs.append(int(epoch))

            _, training_key = random.split(random.PRNGKey(config["experiment"]["seed"]))
            policy = actor_critic(
                rng_key=training_key,
                policy=policy,
                critics=critics,
                targets=nnx.clone(critics),
                dynamics=env.dynamics,
                reward_fn=env.reward_fn,
                alpha=spec.alpha,
                metrics_callback=record_metrics,
                evaluation_callback=record_learning_progress if callback["eval_every"] else None,
                **kwargs,
            )
        training_seconds = time.monotonic() - started
        _save_checkpoint(
            output_dir,
            policy,
            {
                **metadata,
                "epoch": config["training"]["num_learning_epochs"],
                "checkpoint_kind": "final",
                "training_seconds": training_seconds,
                "evaluation_epochs": evaluation_epochs,
                "final_evaluation": final_evaluation,
            },
            source_manifest=source_manifest,
            mark_success=False,
        )
        if wandb_run is not None:
            wandb_run.summary["training_seconds"] = training_seconds
            wandb_run.summary["evaluation_epochs"] = evaluation_epochs
            wandb_run.finish()
            wandb_run = None
        mark_complete(
            output_dir,
            required=("policy.pkl", "results.json", "resolved_config.json", "manifest.json", SOURCE_MANIFEST),
        )
    except BaseException:
        if wandb_run is not None:
            with suppress(Exception):
                wandb_run.finish(exit_code=1)
        raise

    return output_dir


def main(argv: list[str] | None = None) -> Path:
    """Train the selected location policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--policy-id", default="all")
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--bias", type=float, help="Override truth.observation_bias; also sets oracle training bias")
    args = parser.parse_args(argv)
    if (args.output_dir is None) == (args.checkpoint_root is None):
        parser.error("provide exactly one of --output-dir and --checkpoint-root")
    if args.output_dir is not None and args.policy_id == "all":
        parser.error("--output-dir requires one --policy-id")
    config = override_bias(read_config(args.config), args.bias)
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be an unsigned 32-bit integer")
        config["experiment"]["seed"] = args.seed
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        config["training"]["num_learning_epochs"] = args.epochs
    specs = configured_policy_specs(config)
    if args.policy_id not in {"all", *(spec.policy_id for spec in specs)}:
        parser.error(f"unknown policy id {args.policy_id}; available: {[spec.policy_id for spec in specs]}")
    for spec in specs:
        if args.policy_id in ("all", spec.policy_id):
            train_policy(config, spec, args.output_dir or args.checkpoint_root / spec.policy_id)
            jax.clear_caches()
    return args.output_dir or args.checkpoint_root


if __name__ == "__main__":
    main()
