"""Execute exactly the tasks in a reviewed local or Slurm launch manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.plan import STUDIES
from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import fingerprint


def load_plan(path: Path) -> dict:
    """Validate task integrity and configuration hashes before executing anything.

    Args:
        path: Path
            Launch manifest written by ``experiments.plan``.

    Returns:
        dict
            The validated manifest.
    """
    plan = json.loads(path.read_text())
    if plan.get("schema_version") != 1 or plan.get("study") not in STUDIES:
        raise ValueError("unsupported study manifest")
    if fingerprint(plan["tasks"]) != plan["tasks_sha256"]:
        raise ValueError("task manifest fingerprint mismatch")
    for task in plan["tasks"]:
        if file_hash(Path(task["config_path"])) != task["config_sha256"]:
            raise ValueError(f"configuration changed after planning: {task['config_path']}")
        if task["module"] != f"experiments.studies.{plan['study']}.train":
            raise ValueError("task does not belong to the planned study")
    return plan


def main(argv: list[str] | None = None) -> None:
    """Run one indexed task or the entire manifest in its listed order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task-index", type=int)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--count", action="store_true", help="print the Slurm array length")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    plan = load_plan(args.manifest)
    if args.count:
        print(len(plan["tasks"]))
        return
    if args.task_index is not None and not 0 <= args.task_index < len(plan["tasks"]):
        parser.error("task index is outside the manifest")
    indices = range(len(plan["tasks"])) if args.all else (args.task_index,)
    for index in indices:
        task = plan["tasks"][index]
        command = [sys.executable, "-m", task["module"], *task["arguments"]]
        if args.dry_run:
            print(json.dumps({"index": index, "command": command, "output_dir": task["output_dir"]}))
        else:
            subprocess.run(command, cwd=plan["repository_root"], check=True)


if __name__ == "__main__":
    main()
