"""Inspectable training tasks used by both local and Slurm runners."""

import math
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from experiments.shared.artifacts import file_hash


@dataclass(frozen=True)
class Task:
    """One fully specified training invocation."""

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
        """Return the portable manifest representation."""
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
    entrypoint: str = "train",
) -> Task:
    """Bind a study task to its explicit configuration and artifact directory."""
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
        f"experiments.studies.{study}.{entrypoint}",
        ("--config", str(config.resolve()), *arguments, "--output-dir", str(output.resolve())),
        str(config.resolve()),
        file_hash(config),
    )
