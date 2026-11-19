"""Fine-tune matched HTD branches from one nominal policy checkpoint per seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from experiments.shared.artifacts import REPOSITORY_ROOT
from experiments.shared.config import RSACConfig
from experiments.shared.config import checkpoint_values
from experiments.studies.htd_lapse_misspecification.continue_training import (
    continuation_config,
)
from experiments.studies.htd_lapse_misspecification.study import build_entropy_schedule
from experiments.studies.htd_lapse_misspecification.study import read_config
from experiments.studies.htd_lapse_misspecification.study import training_tasks
from experiments.studies.htd_lapse_misspecification.study import validate_role
from experiments.studies.htd_lapse_misspecification.train import train_policy


def finetuning_tasks(config):
    """Seed-major tasks: alpha-1 control, robust alphas, then lapse oracles."""
    tasks = training_tasks(config, "policies") + training_tasks(config, "lapse-oracles")
    return tuple(task for seed in config["experiment"]["seeds"] for task in tasks if task.seed == seed)


def resolve_finetuning_config(config_path: Path, checkpoint_dir: Path, *, task_index: int) -> RSACConfig:
    """Validate the shared source, inherit settings, and apply explicit branch changes."""
    config_path = config_path.expanduser().resolve()
    source = read_config(config_path)
    tasks = finetuning_tasks(source)
    if type(task_index) is not int or not 0 <= task_index < len(tasks):
        raise ValueError(f"fine-tuning task {task_index} is outside 0-{len(tasks) - 1}")
    task = tasks[task_index]
    settings = source["finetuning"]
    allowed = {
        "source_completed_epochs",
        "additional_epochs",
        "num_time_steps",
        "reset_policy_std",
        "entropy",
        "logging",
    }
    if unknown := (settings.keys() - allowed):
        raise ValueError(f"unknown fine-tuning settings: {sorted(unknown)}")
    for name in ("source_completed_epochs", "additional_epochs", "num_time_steps"):
        if type(settings[name]) is not int or settings[name] <= 0:
            raise ValueError(f"finetuning.{name} must be a positive integer")
    config = continuation_config(checkpoint_dir, additional_epochs=settings["additional_epochs"])
    expected = {
        "model": "htd",
        "method": "nominal",
        "alpha": 1.0,
        "lapse_prob": 0.01,
        "inner_exponent": 1.0,
        "outer_exponent": 1.0,
        "seed": task.seed,
        "initial_epoch": settings["source_completed_epochs"],
        "num_time_steps": settings["num_time_steps"],
    }
    mismatches = {
        name: (value, checkpoint_values(config).get(name, None))
        for name, value in expected.items()
        if checkpoint_values(config).get(name, None) != value
    }
    if mismatches:
        raise ValueError(f"shared nominal checkpoint mismatch: {mismatches}")
    std = settings["reset_policy_std"]
    if isinstance(std, bool) or not isinstance(std, (int, float)) or (not math.isfinite(std)) or (std <= 0):
        raise ValueError("reset_policy_std must be finite and positive")
    if not config.policy["policy_min_log_std"] <= math.log(std) <= config.policy["policy_max_log_std"]:
        raise ValueError("reset_policy_std lies outside the saved decoder's log-std bounds")
    source_schedule = build_entropy_schedule(config)
    source_entropy = (
        float(source_schedule(config.run["entropy_schedule_epoch_offset"]))
        if source_schedule is not None
        else config.entropy["entropy_init_mult"]
    )
    entropy = settings["entropy"]
    entropy_fields = {
        "entropy_schedule",
        "entropy_init_mult",
        "entropy_final_mult",
        "entropy_hold_epochs",
        "entropy_decay_epochs",
        "entropy_learning_rate",
        "entropy_decay_rate",
    }
    if set(entropy) != entropy_fields:
        raise ValueError(f"finetuning.entropy must contain exactly {sorted(entropy_fields)}")
    if entropy["entropy_schedule"] != "exponential":
        raise ValueError("fine-tuning requires continuous exponential entropy decay")
    if not math.isclose(source_entropy, entropy["entropy_init_mult"], rel_tol=1e-06, abs_tol=0):
        raise ValueError("fine-tuning entropy_init_mult must match the source's ending multiplier")
    for name, value in entropy.items():
        config.entropy[name] = value
    config.run["entropy_schedule_epoch_offset"] = 0
    build_entropy_schedule(config)
    config.run["method"] = task.method
    config.run["alpha"] = task.alpha
    config.model["epsilon"] = config.model["lapse_prob"] = config.model["training_lapse_prob"] = config.model[
        "evaluation_lapse_prob"
    ] = task.lapse_prob
    validate_role(
        config.run["method"],
        config.run["alpha"],
        config.model["outer_exponent"],
        config.model["inner_exponent"],
        config.model["lapse_prob"],
    )
    logging = settings.get("logging", {})
    if logging.keys() - {"wandb_group"}:
        raise ValueError("finetuning.logging supports only wandb_group; other logging settings are inherited")
    if "wandb_group" in logging:
        config.logging["wandb_group"] = logging["wandb_group"]
    output_root = Path(source["experiment"]["output_root"]).expanduser()
    config.experiment["output_root"] = str((REPOSITORY_ROOT / output_root).resolve())
    config.run["config_path"] = str(config_path)
    config.run["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    config.run["continuation"].update(
        kind="nominal_policy_finetuning",
        policy_std_reset=float(std),
        policy_std_reset_space="pre_tanh",
        policy_std_reset_timing="once_after_loading_before_training",
        reset_state=[*config.run["continuation"]["reset_state"], "policy_std_output_head"],
        entropy_schedule="local fine-tuning epochs, starting at the source ending multiplier",
        source_ending_entropy_mult=source_entropy,
        task_index=task_index,
        branch_directory=task.policy_directory,
    )
    return config


def main(argv: list[str] | None = None) -> Path | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".toml"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="validate and print settings without training")
    args = parser.parse_args(argv)
    config = resolve_finetuning_config(args.config, args.checkpoint_dir, task_index=args.task_index)
    policy_id = (
        f"oracle-lapse-{config.model['lapse_prob']:g}"
        if config.run["method"] == "oracle"
        else f"alpha-{config.run['alpha']:g}"
    )
    output_dir = args.output_dir or Path(config.experiment["output_root"]) / str(config.run["seed"]) / policy_id
    output_dir = output_dir.expanduser().resolve()
    source_dir = Path(config.run["continuation"]["source_dir"])
    if output_dir.is_relative_to(source_dir) or source_dir.is_relative_to(output_dir):
        raise ValueError("fine-tuning output must be separate from the source checkpoint")
    if args.dry_run:
        print(
            json.dumps({"config": checkpoint_values(config), "output_dir": str(output_dir)}, indent=2, allow_nan=False)
        )
        return None
    return train_policy(config, output_dir=output_dir)


if __name__ == "__main__":
    main()
