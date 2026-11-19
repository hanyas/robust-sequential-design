"""Continue an HTD policy from its saved weights and original configuration.

Legacy checkpoints contain no critics, optimizer state, or replay. These are
initialized afresh; the policy weights and entropy schedule's epoch are retained.
The source checkpoint is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.shared.config import RSACConfig
from experiments.shared.config import checkpoint_config
from experiments.studies.htd_lapse_misspecification.study import (
    checkpoint_lapse_metadata,
)
from experiments.studies.htd_lapse_misspecification.train import train_policy


def continuation_config(checkpoint_dir: Path, *, additional_epochs: int) -> RSACConfig:
    """Inherit every training setting and record the precise initialization."""
    if type(additional_epochs) is not int or additional_epochs <= 0:
        raise ValueError("additional_epochs must be a positive integer")
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    names = ("policy.pkl", "results.json", "_SUCCESS")
    if not all((checkpoint_dir / name).is_file() for name in names):
        raise FileNotFoundError(f"incomplete policy checkpoint: {checkpoint_dir}")
    result = json.loads((checkpoint_dir / "results.json").read_text())
    if result.get("schema_version") != 1:
        raise ValueError("unsupported HTD checkpoint schema")
    config = checkpoint_lapse_metadata(result["config"])
    completed = config.get("initial_epoch", 0) + config["num_learning_epochs"]
    if type(completed) is not int or completed <= 0:
        raise ValueError("checkpoint has an invalid completed epoch count")
    if result.get("completed_learning_epochs", completed) != completed:
        raise ValueError("checkpoint completed epoch count disagrees with its configuration")
    if not result.get("learning_curve") or result["learning_curve"][-1]["time/epoch"] != completed:
        raise ValueError("checkpoint has no final training callback for its completed epochs")
    config.update(
        initial_epoch=completed,
        entropy_schedule_epoch_offset=(
            config.get("entropy_schedule_epoch_offset", config.get("initial_epoch", 0)) + config["num_learning_epochs"]
        ),
        num_learning_epochs=additional_epochs,
        continuation={
            "kind": "policy_weights_only",
            "source_dir": str(checkpoint_dir),
            "sha256": {name: hashlib.sha256((checkpoint_dir / name).read_bytes()).hexdigest() for name in names},
            "source_completed_epochs": completed,
            "additional_epochs": additional_epochs,
            "target_completed_epochs": completed + additional_epochs,
            "reset_state": ["critics", "target_critics", "optimizers", "replay_buffer"],
            "training_rng": "fold original training key with source completed epoch count",
            "entropy_schedule": "continue at source completed epoch count",
        },
    )
    return checkpoint_config(config)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--additional-epochs", type=int, default=2500)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    config = continuation_config(args.checkpoint_dir, additional_epochs=args.additional_epochs)
    output_dir = args.output_dir.expanduser().resolve()
    source_dir = Path(config.run["continuation"]["source_dir"])
    if output_dir.is_relative_to(source_dir) or source_dir.is_relative_to(output_dir):
        raise ValueError("continuation output must be separate from its source checkpoint")
    return train_policy(config, output_dir=output_dir)


if __name__ == "__main__":
    main()
