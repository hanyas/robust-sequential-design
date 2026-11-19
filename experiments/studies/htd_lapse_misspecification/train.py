"""Train one HTD RSAC policy, optionally from saved policy weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path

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
from experiments.studies.htd_lapse_misspecification.study import (
    ENTROPY_SCHEDULE_DEFAULTS,
)
from experiments.studies.htd_lapse_misspecification.study import build_entropy_schedule
from experiments.studies.htd_lapse_misspecification.study import build_policy
from experiments.studies.htd_lapse_misspecification.study import (
    checkpoint_lapse_metadata,
)
from experiments.studies.htd_lapse_misspecification.study import create_env
from experiments.studies.htd_lapse_misspecification.study import model_lapse_prob
from experiments.studies.htd_lapse_misspecification.study import resolve_training_config
from experiments.studies.htd_lapse_misspecification.study import validate_role
from robayesed.bamdp import actor_critic
from robayesed.bamdp import smc_for_bamdp
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.utils import format_metrics
from robayesed.utils import load_module_state
from robayesed.utils import save_module_state


def build_agent(config: RSACConfig, env):
    """Initialize policy then critics from the same deterministic RNG stream."""
    rngs = nnx.Rngs(config.run["seed"])
    policy = build_policy(config, env, rngs=rngs)
    critics = build_critics(critic_settings(config.critic, prefix="critic_"), env, tokenizer="pair", rngs=rngs)
    return policy, critics, nnx.clone(critics)


def _completed_run_matches(output_dir: Path, config: RSACConfig) -> bool:
    if not (output_dir / "_SUCCESS").is_file():
        return False
    if not all(((output_dir / name).is_file() for name in ("results.json", "policy.pkl"))):
        raise RuntimeError(f"completed run is missing checkpoint files: {output_dir}")
    recorded = checkpoint_lapse_metadata(json.loads((output_dir / "results.json").read_text())["config"])
    expected = {
        key: value
        for key, value in checkpoint_lapse_metadata(checkpoint_values(config)).items()
        if key not in ("config_path", "output_root")
    }
    mismatches = {
        key: (value, recorded.get(key))
        for key, value in expected.items()
        if recorded.get(key, "constant" if key == "entropy_schedule" else None) != value
    }
    expected_schedule = expected.get("entropy_schedule", "constant")
    recorded_schedule = recorded.get("entropy_schedule", "constant")
    if expected_schedule != recorded_schedule:
        mismatches["entropy_schedule"] = (expected_schedule, recorded_schedule)
    if recorded.get("continuation") != expected.get("continuation"):
        mismatches["continuation"] = (expected.get("continuation"), recorded.get("continuation"))
    if mismatches:
        raise RuntimeError(f"completed run fingerprint mismatch at {output_dir}: {mismatches}")
    return True


def reset_policy_std(policy: GaussPoolingPolicy, std: float) -> None:
    """Reset only the state-dependent std output layer, before tanh."""
    decoder = policy.head.decoder
    if not isinstance(decoder, MultiHeadGaussDecoder):
        raise TypeError("std reset requires a MultiHeadGaussDecoder")
    if not math.isfinite(std) or std <= 0:
        raise ValueError("policy reset std must be finite and positive")
    log_std = math.log(std)
    if not decoder.min_log_std <= log_std <= decoder.max_log_std:
        raise ValueError("policy reset std lies outside the decoder's log-std bounds")
    decoder.head_log_std.kernel[...] = jnp.zeros_like(decoder.head_log_std.kernel[...])
    if decoder.head_log_std.bias is None:
        raise ValueError("std reset requires a biased output head")
    decoder.head_log_std.bias[...] = jnp.full_like(decoder.head_log_std.bias[...], log_std)


def train_policy(config: RSACConfig, *, output_dir: Path | None = None):
    """Train one policy and publish its complete checkpoint atomically."""
    validate_role(
        config.run["method"],
        config.run["alpha"],
        config.model["outer_exponent"],
        config.model["inner_exponent"],
        model_lapse_prob(config.model),
    )
    config.model.update(checkpoint_lapse_metadata(config.model))
    initial_epoch = config.run.get("initial_epoch", 0)
    if type(initial_epoch) is not int or initial_epoch < 0:
        raise ValueError("initial_epoch must be a nonnegative integer")
    entropy_schedule = build_entropy_schedule(config)
    entropy_epoch_offset = config.run.get("entropy_schedule_epoch_offset", initial_epoch)
    if type(entropy_epoch_offset) is not int or entropy_epoch_offset < 0:
        raise ValueError("entropy_schedule_epoch_offset must be a nonnegative integer")
    if entropy_schedule is not None and entropy_epoch_offset:
        base_schedule = entropy_schedule
        entropy_schedule = lambda epoch: base_schedule(entropy_epoch_offset + epoch)
    label = f"{config.run['method']}-alpha{config.run['alpha']:g}-outer{config.model['outer_exponent']:g}-seed{config.run['seed']}"
    if config.model["inner_exponent"] != 1.0:
        label += f"-inner{config.model['inner_exponent']:g}"
    if config.model["lapse_prob"] != 0.01:
        label += f"-lapse{config.model['lapse_prob']:g}"
    if initial_epoch:
        label += f"-continue{initial_epoch}-to{initial_epoch + config.optimization['num_learning_epochs']}"
    final_dir = (output_dir or Path(config.experiment["output_root"]) / f"{label}{get_unique_identifier()}").resolve()
    if _completed_run_matches(final_dir, config):
        print(f"Reusing completed run at {final_dir}", flush=True)
        return final_dir
    if final_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run directory: {final_dir}")
    train_env = create_env(config)
    eval_env = create_env(config, evaluation=True)
    policy, critics, targets = build_agent(config, train_env)
    continuation = config.run.get("continuation", None)
    if continuation is not None:
        source = Path(continuation["source_dir"])
        for name, expected_hash in continuation["sha256"].items():
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError(f"continuation checkpoint changed: {source / name}")
        load_module_state(source / "policy.pkl", policy)
        if "policy_std_reset" in continuation:
            reset_policy_std(policy, continuation["policy_std_reset"])
            print(f"Reset std output head once to pre-tanh sigma={continuation['policy_std_reset']:g}", flush=True)
        print(
            f"Loaded policy from {source}; continuing epochs {initial_epoch + 1}–{initial_epoch + config.optimization['num_learning_epochs']} with fresh critics, optimizers, and replay.",
            flush=True,
        )
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    attempt = final_dir.with_name(f".{final_dir.name}.attempt-{uuid.uuid4().hex[:8]}")
    attempt.mkdir()
    write_run_manifest(
        attempt,
        resolved_config(config),
        initialization=config.run.get("continuation"),
        seed_convention="training=split(PRNGKey(seed))[1], folded with initial epoch on continuation; monitoring=fold_in(PRNGKey(seed), completed epoch)",
    )
    started = time.monotonic()
    learning_curve = []
    training_metrics = {
        "entropy/value": (
            float(entropy_schedule(0)) if entropy_schedule is not None else config.entropy["entropy_init_mult"]
        )
    }
    wandb_run = None
    try:
        if config.logging["use_wandb"]:
            wandb_run = wandb.init(
                entity=config.logging["wandb_entity"],
                project=config.logging["wandb_project"],
                group=config.logging["wandb_group"],
                name=label,
                job_type=config.run["method"],
                config=checkpoint_values(config),
                dir=attempt,
                mode=config.logging["wandb_mode"],
            )
        rng_key = random.PRNGKey(config.run["seed"])

        def record_training_metrics(epoch, metrics):
            if epoch % config.callback["eval_every"] != 0 and epoch != config.optimization["num_learning_epochs"]:
                return
            for name in ("entropy/value", "policy/log_prob", "policy/action_entropy"):
                if name in metrics:
                    value = float(jnp.mean(metrics[name]))
                    if not math.isfinite(value):
                        raise FloatingPointError(f"HTD {name} became non-finite at epoch {epoch}")
                    training_metrics[name] = value

        def record_learning_progress(epoch):
            if epoch % config.callback["eval_every"] != 0 and epoch != config.optimization["num_learning_epochs"]:
                return
            history, _, log_evidence, _, belief_info = smc_for_bamdp(
                rng_key=random.fold_in(rng_key, initial_epoch + epoch),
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
            objective = objective_value(returns, log_evidence, config.run["alpha"])
            if not bool(jnp.all(jnp.isfinite(returns)) & jnp.isfinite(objective)):
                raise FloatingPointError(f"HTD evaluation became non-finite at epoch {epoch}")
            metrics = {
                "run/seed": config.run["seed"],
                "run/method": config.run["method"],
                "run/alpha": config.run["alpha"],
                "run/outer_exponent": config.model["outer_exponent"],
                "run/inner_exponent": config.model["inner_exponent"],
                "run/training_lapse_prob": config.model["training_lapse_prob"],
                "run/evaluation_lapse_prob": config.model["evaluation_lapse_prob"],
                "eval/J_alpha": float(objective),
                "eval/return_mean": float(jnp.mean(returns)),
                "eval/return_min": float(jnp.min(returns)),
                "eval/return_max": float(jnp.max(returns)),
                "policy/base_entropy": float(policy.entropy()),
                "time/epoch": initial_epoch + epoch,
                "time/elapsed_seconds": time.monotonic() - started,
                **training_metrics,
            }
            if bool(jnp.any(belief_info.resampled)):
                accepted = jnp.where(belief_info.resampled, belief_info.move_acceptance, 0.0)
                metrics["belief/move_accept"] = float(jnp.sum(accepted) / jnp.sum(belief_info.resampled))
            learning_curve.append(metrics)
            record_event(attempt, "evaluation", initial_epoch + epoch, metrics)
            print(format_metrics(metrics), flush=True)
            if wandb_run is not None:
                wandb_run.log(metrics, step=initial_epoch + epoch)

        _, training_key = random.split(rng_key)
        if initial_epoch:
            training_key = random.fold_in(training_key, initial_epoch)
        policy = actor_critic(
            rng_key=training_key,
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
            critic_learning_rate=config.optimization["critic_learning_rate"],
            polyak_learning_rate=config.optimization["polyak_learning_rate"],
            entropy_learning_rate=config.entropy["entropy_learning_rate"] or None,
            entropy_decay_rate=config.entropy["entropy_decay_rate"],
            entropy_schedule=entropy_schedule,
            max_gradient_norm=config.optimization["max_gradient_norm"],
            evaluation_callback=record_learning_progress,
            metrics_callback=record_training_metrics,
        )
        elapsed = time.monotonic() - started
        save_module_state(attempt / "policy.pkl", policy)
        result = {
            "schema_version": 1,
            "config": checkpoint_values(config),
            "training_seconds": elapsed,
            "completed_learning_epochs": initial_epoch + config.optimization["num_learning_epochs"],
            "learning_curve": learning_curve,
        }
        (attempt / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        if wandb_run is not None:
            wandb_run.summary["training_seconds"] = elapsed
            wandb_run.finish()
            wandb_run = None
        mark_complete(attempt, required=("policy.pkl", "results.json", "resolved_config.json", "manifest.json"))
        os.replace(attempt, final_dir)
    except BaseException:
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        print(f"Incomplete training retained at {attempt}", flush=True)
        raise
    print(f"Saved run to {final_dir}", flush=True)
    return final_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("policies.toml"))
    parser.add_argument("--method", choices=("nominal", "robust", "oracle"), default="nominal")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--outer-exponent", type=float, default=1.0)
    parser.add_argument("--inner-exponent", type=float)
    parser.add_argument("--lapse-prob", type=float, help="fixed likelihood lapse floor; nominal/robust require 0.01")
    parser.add_argument("--num-time-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--entropy-schedule", choices=("constant", "cosine", "exponential"))
    parser.add_argument("--entropy-init-mult", type=float)
    parser.add_argument("--entropy-final-mult", type=float)
    parser.add_argument("--entropy-hold-epochs", type=int)
    parser.add_argument("--entropy-decay-epochs", type=int)
    args = parser.parse_args(argv)
    config = resolve_training_config(
        args.config.expanduser().resolve(),
        method=args.method,
        alpha=args.alpha,
        outer_exponent=args.outer_exponent,
        seed=args.seed,
        inner_exponent=args.inner_exponent,
        lapse_prob=args.lapse_prob,
        num_time_steps=args.num_time_steps,
        entropy_options={
            name: value
            for name in ("entropy_schedule", "entropy_init_mult", *ENTROPY_SCHEDULE_DEFAULTS)
            if (value := getattr(args, name)) is not None
        },
    )
    return train_policy(config, output_dir=args.output_dir.expanduser() if args.output_dir else None)


if __name__ == "__main__":
    main()
