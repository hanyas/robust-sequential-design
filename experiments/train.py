"""Train one study policy and record its checkpoints, learning curve and provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
from flax import nnx
from jax import random

from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.networks import build_critics
from experiments.shared.networks import build_policy
from experiments.shared.provenance import capture_source_manifest
from experiments.shared.study import SOURCE_MANIFEST
from experiments.shared.study import STUDIES
from experiments.shared.study import PolicySpec
from experiments.shared.study import Study
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import create_env
from experiments.shared.study import entropy_settings
from experiments.shared.study import load_study
from experiments.shared.study import monitoring_settings
from experiments.shared.study import read_config
from robayesed.bamdp import actor_critic
from robayesed.bamdp import smc_for_bamdp
from robayesed.utils import save_module_state

SEED_CONVENTION = "training=split(PRNGKey(seed))[1]; monitoring=fold_in(PRNGKey(seed),10000), reused"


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


def objective_value(returns, log_evidence, alpha: float):
    """Entropy-free monitoring objective; the mean return at ``alpha == 1``.

    Args:
        returns
            Per-trajectory undiscounted returns.
        log_evidence
            Log-evidence estimate of the history particle system.
        alpha: float
            Robustness parameter.

    Returns:
        Array
            Scalar objective estimate.
    """
    return jnp.mean(returns) if alpha == 1.0 else log_evidence / ((alpha - 1.0) / alpha)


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
    metrics = {
        "eval/J_alpha": float(objective_value(returns, log_evidence, spec.alpha)),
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


def _save_checkpoint(directory: Path, policy, metadata: dict, source_manifest: dict, *, mark_success: bool) -> None:
    """Write a policy snapshot with its metadata and source manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / SOURCE_MANIFEST, source_manifest)
    save_module_state(directory / "policy.pkl.tmp", policy)
    (directory / "policy.pkl.tmp").replace(directory / "policy.pkl")
    write_json(directory / "results.json", metadata)
    if mark_success:
        (directory / "_SUCCESS").write_text("complete\n")


def train_policy(study: Study, config: dict, spec: PolicySpec, output_dir: Path | str) -> Path:
    """Train one policy and write its checkpoints, learning curve and provenance.

    Args:
        study: Study
            Study hooks.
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
    env = create_env(study, config, spec)
    eval_env = create_env(study, config, spec) if callback["eval_every"] else None
    kwargs = training_kwargs(config)
    checkpoint = config.get("checkpoint", {})
    interval = checkpoint.get("every_epochs", 250)
    report_interval = checkpoint.get("report_every_epochs", 100)
    if type(interval) is not int or interval < 0 or type(report_interval) is not int or report_interval < 1:
        raise ValueError("checkpoint.every_epochs must be nonnegative; report_every_epochs must be positive")
    seed, objective, epochs = config["experiment"]["seed"], config["experiment"]["objective"], kwargs["num_learning_epochs"]
    rngs = nnx.Rngs(seed)
    policy = build_policy(config["policy"], env, rngs=rngs)
    critics = build_critics(config["critic"], env, rngs=rngs)
    output_dir.mkdir(parents=True, exist_ok=False)
    source_manifest = capture_source_manifest()
    write_run_manifest(output_dir, config, seed_convention=SEED_CONVENTION, provenance=source_manifest)
    write_json(output_dir / SOURCE_MANIFEST, source_manifest)
    metadata = {
        **asdict(spec),
        "objective": objective,
        "training_seed": seed,
        "training_dgp": spec.train_model,
        "policy_input": "raw observation/design histories; no deployment belief updates",
        "config": config,
        "epoch": 0,
        "checkpoint_kind": "in_progress",
        "source_manifest": {
            "path": SOURCE_MANIFEST,
            "sha256": hashlib.sha256((output_dir / SOURCE_MANIFEST).read_bytes()).hexdigest(),
        },
        "monitoring": {
            "eval_every": callback["eval_every"],
            "num_eval_history_particles": callback["num_eval_history_particles"],
            "objective": "Undiscounted training-model J_alpha without entropy or slew penalties; stochastic policy.",
            "evaluation_key": "fold_in(PRNGKey(training_seed), 10000), reused at every evaluation epoch",
        },
    }
    write_json(output_dir / "results.json", metadata)
    started = time.monotonic()
    wandb_run = None
    evaluation_epochs = []
    final_evaluation = None
    evaluation_key = random.fold_in(random.PRNGKey(seed), 10_000)
    try:
        if logging["use_wandb"]:
            import wandb

            wandb_run = wandb.init(
                entity=logging["wandb_entity"],
                project=logging["wandb_project"],
                group=logging["wandb_group"],
                name=f"{study.BENCHMARK}-{objective}-{spec.policy_id}-seed{seed}",
                job_type=spec.role,
                config={**config, "policy_spec": asdict(spec)},
                dir=str(output_dir.resolve()),
                mode=logging["wandb_mode"],
            )
            # Training and evaluation both emit an event at evaluation epochs; a shared explicit
            # x-axis keeps both without reusing W&B log steps.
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
                    "alpha": spec.alpha,
                    "epoch": int(epoch),
                    "time/epoch": int(epoch),
                    "elapsed_seconds": time.monotonic() - started,
                    **values,
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                if wandb_run is not None:
                    wandb_run.log(row)
                if event == "evaluation" or epoch == 1 or epoch % report_interval == 0 or epoch == epochs:
                    print(json.dumps(row), flush=True)
                return row

            def record_metrics(epoch, metrics):
                values = {key: float(jnp.mean(value)) for key, value in metrics.items()}
                if not all(math.isfinite(value) for value in values.values()):
                    raise FloatingPointError(f"non-finite training metrics at epoch {epoch}: {values}")
                emit(epoch, "training", values)
                if interval and epoch % interval == 0:
                    snapshot = {
                        **metadata,
                        "epoch": int(epoch),
                        "checkpoint_kind": "intermediate",
                        "training_seconds": time.monotonic() - started,
                    }
                    directory = output_dir / "checkpoints" / f"epoch_{epoch:06d}"
                    _save_checkpoint(directory, policy, snapshot, source_manifest, mark_success=True)

            def record_learning_progress(epoch):
                nonlocal final_evaluation
                if epoch % callback["eval_every"] != 0 and epoch != epochs:
                    return
                values = evaluate_learning_progress(config, spec, policy, eval_env, evaluation_key)
                final_evaluation = emit(epoch, "evaluation", values)
                evaluation_epochs.append(int(epoch))

            _, training_key = random.split(random.PRNGKey(seed))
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
        final = {
            **metadata,
            "epoch": epochs,
            "checkpoint_kind": "final",
            "training_seconds": training_seconds,
            "evaluation_epochs": evaluation_epochs,
            "final_evaluation": final_evaluation,
        }
        _save_checkpoint(output_dir, policy, final, source_manifest, mark_success=False)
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
    """Train one configured policy of a study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--config", type=Path, help="study configuration; the study's config.toml by default")
    parser.add_argument("--seed", type=int, help="training seed overriding experiment.seed")
    parser.add_argument("--objective", choices=("sibson", "arimoto"), help="objective overriding experiment.objective")
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    study = load_study(args.study)
    config = read_config(study, args.config, seed=args.seed, objective=args.objective)
    specs = {spec.policy_id: spec for spec in configured_policy_specs(study, config)}
    if args.policy_id not in specs:
        parser.error(f"unknown policy id {args.policy_id}; available: {list(specs)}")
    return train_policy(study, config, specs[args.policy_id], args.output_dir)


if __name__ == "__main__":
    main()
