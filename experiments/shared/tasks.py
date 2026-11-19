"""Inspectable training tasks used by both local and Slurm runners."""

import math
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from experiments.shared.artifacts import file_hash


@dataclass(frozen=True)
class Task:
    """One fully specified training invocation.

    Attributes:
        seed: int
            Training seed.
        role: str
            Policy role: nominal, robust or oracle.
        alpha: float
            Robustness parameter in (0, 1].
        scenario: str
            Readable description of the training model.
        initialization: str
            Initialization label.
        output_dir: str
            Absolute checkpoint directory.
        module: str
            Training module run with ``python -m``.
        arguments: tuple[str, ...]
            Command-line arguments of the training module.
        config_path: str
            Absolute configuration path.
        config_sha256: str
            Configuration file hash at planning time.
    """

    seed: int
    role: str
    alpha: float
    scenario: str
    initialization: str
    output_dir: str
    module: str
    arguments: tuple[str, ...]
    config_path: str
    config_sha256: str

    def record(self) -> dict:
        """Return the portable manifest representation.

        Returns:
            dict
                The task fields as a dictionary.
        """
        return asdict(self)


def training_task(
    *,
    study: str,
    config: Path,
    campaign: Path,
    seed: int,
    role: str,
    alpha: float,
    policy_id: str,
    scenario: str,
    arguments: list[str],
    initialization: str = "fresh",
) -> Task:
    """Bind a study task to its explicit configuration and artifact directory.

    Args:
        study: str
            Study package name under ``experiments.studies``.
        config: Path
            Configuration file.
        campaign: Path
            Campaign root; the task writes to ``checkpoints/<seed>/<policy_id>`` below it.
        seed: int
            Unsigned 32-bit training seed.
        role: str
            Policy role.
        alpha: float
            Robustness parameter in (0, 1].
        policy_id: str
            Checkpoint directory name.
        scenario: str
            Readable description of the training model.
        arguments: list[str]
            Extra arguments of the study's training module.
        initialization: str
            Initialization label.

    Returns:
        Task
            Task running the study's ``train`` module.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("training seed must be an unsigned 32-bit integer")
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("training alpha must lie in (0, 1]")
    output = campaign / "checkpoints" / str(seed) / policy_id
    return Task(
        seed,
        role,
        alpha,
        scenario,
        initialization,
        str(output.resolve()),
        f"experiments.studies.{study}.train",
        ("--config", str(config.resolve()), *arguments, "--output-dir", str(output.resolve())),
        str(config.resolve()),
        file_hash(config),
    )
