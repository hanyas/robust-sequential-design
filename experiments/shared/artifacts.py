"""Atomic artifact writes, fingerprints and compatibility with saved campaigns."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPOSITORY_ROOT / "experiments" / "artifacts"


def fingerprint(value: Any) -> str:
    """Hash a canonical JSON representation of resolved settings.

    Args:
        value: Any
            JSON-serializable value without non-finite floats.

    Returns:
        str
            Hex SHA-256 digest of the sorted, compact JSON encoding.
    """
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    """Hash file contents without changing the artifact.

    Args:
        path: Path
            File to hash.

    Returns:
        str
            Hex SHA-256 digest of the file bytes.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Replace a JSON file atomically after serializing finite values.

    Args:
        path: Path
            Destination file; missing parent directories are created.
        value: Any
            JSON-serializable value without non-finite floats.
    """
    contents = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(contents)
    os.replace(temporary, path)


def write_run_manifest(
    directory: Path, config: dict, *, initialization: dict | None = None, seed_convention: str
) -> None:
    """Record resolved settings, initialization and source before a run starts.

    Args:
        directory: Path
            Run directory receiving ``resolved_config.json`` and ``manifest.json``.
        config: dict
            Resolved run configuration.
        initialization: dict | None
            Initialization record, defaulting to a fresh start.
        seed_convention: str
            How the run derives its random keys.
    """
    from experiments.shared.provenance import capture_source_manifest

    write_json(directory / "resolved_config.json", config)
    write_json(
        directory / "manifest.json",
        {
            "schema_version": 1,
            "config_sha256": fingerprint(config),
            "initialization": initialization or {"kind": "fresh"},
            "seed_convention": seed_convention,
            "provenance": capture_source_manifest(),
        },
    )


def mark_complete(directory: Path, *, required: tuple[str, ...]) -> None:
    """Record output checksums before publishing the completion marker.

    Args:
        directory: Path
            Artifact directory that receives ``checksums.json`` and ``_SUCCESS``.
        required: tuple[str, ...]
            File names that must exist; their hashes are recorded.
    """
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"incomplete artifacts in {directory}: {missing}")
    write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in required})
    temporary = directory / "._SUCCESS.tmp"
    temporary.write_text("complete\n")
    temporary.replace(directory / "_SUCCESS")


def verify_checksums(directory: Path) -> None:
    """Verify new bundles while allowing older bundles without checksum records.

    Args:
        directory: Path
            Artifact directory, checked against its ``checksums.json`` when present.
    """
    path = directory / "checksums.json"
    if path.is_file():
        for name, expected in json.loads(path.read_text()).items():
            if file_hash(directory / name) != expected:
                raise ValueError(f"artifact checksum mismatch: {directory / name}")


def checkpoint_directory(root: Path, seed: int, policy_id: str, *, legacy_id: str | None = None) -> Path:
    """Resolve the new checkpoint layout or an intact historical bundle.

    Args:
        root: Path
            Campaign root.
        seed: int
            Training seed.
        policy_id: str
            Policy identifier in the current layout.
        legacy_id: str | None
            Policy identifier in older layouts, defaulting to ``policy_id``.

    Returns:
        Path
            The first candidate holding ``_SUCCESS``, otherwise the current-layout directory.
    """
    candidates = (
        root / "checkpoints" / str(seed) / policy_id,
        root / str(seed) / policy_id,
        root / "seeds" / f"seed-{seed}" / "policies" / (legacy_id or policy_id),
        root / "checkpoints" / "seeds" / f"seed-{seed}" / "policies" / (legacy_id or policy_id),
        root / (legacy_id or policy_id),
    )
    return next((path for path in candidates if (path / "_SUCCESS").is_file()), candidates[0])
