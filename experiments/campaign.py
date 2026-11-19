"""Prepare, run and submit a study campaign of training, evaluation and reports from a frozen source snapshot."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.cvar import analyze
from experiments.report import aggregate
from experiments.report import matched_scores
from experiments.report import write_report
from experiments.shared.artifacts import REPOSITORY_ROOT
from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.study import STUDIES
from experiments.shared.study import Study
from experiments.shared.study import check_training_record
from experiments.shared.study import checkpoint_name
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import deployment
from experiments.shared.study import load_study
from experiments.shared.study import read_config
from experiments.shared.study import study_name

MODULE = "experiments.campaign"
DEFAULT_SLURM = Path(__file__).with_name("slurm.toml")
# Repository paths copied into the frozen source, besides the study's own directory.
SOURCE = (
    "pyproject.toml",
    "robayesed",
    "experiments/__init__.py",
    "experiments/campaign.py",
    "experiments/cvar.py",
    "experiments/evaluate.py",
    "experiments/report.py",
    "experiments/train.py",
    "experiments/shared",
    "experiments/studies/__init__.py",
)
COMMON_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
}
# Environment of each stage, locally and on Slurm: float32 training, float64 deployment.
STAGE_ENV = {
    "train": {**COMMON_ENV, "JAX_ENABLE_X64": "false"},
    "evaluate": {**COMMON_ENV, "JAX_ENABLE_X64": "true"},
    "report": COMMON_ENV,
}


def _require(condition, message):
    """Raise ``ValueError`` with ``message`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


def _seeds(values, name):
    """Check a list of at least two unique unsigned 32-bit seeds, as the crossed bootstrap requires."""
    _require(
        isinstance(values, list)
        and len(values) >= 2
        and len(set(values)) == len(values)
        and all(type(v) is int and 0 <= v < 2**32 for v in values),
        f"{name} must list at least two unique unsigned 32-bit integers",
    )
    return values


def campaign_settings(config: dict) -> dict:
    """Validate the ``campaign`` section of a study configuration.

    Args:
        config: dict
            Study configuration.

    Returns:
        dict
            Objectives, evaluation banks, split label and bootstrap settings.
    """
    settings = config.get("campaign", {})
    expected = {"objectives", "evaluation_seeds", "split", "bootstrap_draws", "bootstrap_seed"}
    _require(settings.keys() == expected, f"[campaign] must set exactly {sorted(expected)}")
    objectives = settings["objectives"]
    _require(
        isinstance(objectives, list)
        and objectives
        and len(set(objectives)) == len(objectives)
        and set(objectives) <= {"sibson", "arimoto"},
        "campaign.objectives must be unique sibson/arimoto entries",
    )
    _seeds(settings["evaluation_seeds"], "campaign.evaluation_seeds")
    _require(settings["split"] in ("exploratory", "fresh"), "campaign.split must be exploratory or fresh")
    _require(type(settings["bootstrap_draws"]) is int and settings["bootstrap_draws"] > 0, "invalid bootstrap draws")
    _require(type(settings["bootstrap_seed"]) is int and settings["bootstrap_seed"] >= 0, "invalid bootstrap seed")
    return settings


def slurm_settings(path: Path | str) -> dict:
    """Load and validate the cluster settings of a campaign.

    Args:
        path: Path | str
            TOML file such as ``experiments/slurm.toml``.

    Returns:
        dict
            Python interpreter, account, partition, GPU cap and per-stage resources.
    """
    with Path(path).open("rb") as stream:
        slurm = tomllib.load(stream)
    stages = ("train", "evaluate", "report")
    _require(
        slurm.keys() == {"python", "account", "partition", "max_gpus", *stages},
        "Slurm settings need python, account, partition, max_gpus and train/evaluate/report resources",
    )
    _require(type(slurm["max_gpus"]) is int and slurm["max_gpus"] > 0, "max_gpus must be a positive integer")
    for stage in stages:
        expected = {"gpus", "cpus", "memory", "time"} | ({"trainings_per_gpu", "memory_fraction"} if stage == "train" else set())
        _require(slurm[stage].keys() == expected, f"slurm {stage} resources must set exactly {sorted(expected)}")
    train = slurm["train"]
    _require(
        type(train["trainings_per_gpu"]) is int
        and train["trainings_per_gpu"] > 0
        and 0 < train["memory_fraction"] * train["trainings_per_gpu"] <= 1,
        "concurrent trainings must share at most one GPU's memory",
    )
    return slurm


def training_tasks(study: Study, config_path: Path, settings: dict, seeds: list[int]) -> list[dict]:
    """Training runs of a campaign; nominal and oracle are trained once, under the first objective.

    Args:
        study: Study
            Study hooks.
        config_path: Path
            Study configuration.
        settings: dict
            Validated campaign settings.
        seeds: list[int]
            Training seeds.

    Returns:
        list[dict]
            Seed, objective, policy identifier and checkpoint directory of each run.
    """
    first = settings["objectives"][0]
    tasks = []
    for seed in seeds:
        for objective in settings["objectives"]:
            config = read_config(study, config_path, seed=seed, objective=objective)
            for spec in configured_policy_specs(study, config):
                if spec.alpha == 1.0 and objective != first:
                    continue
                directory = f"checkpoints/{seed}/{checkpoint_name(spec, objective)}"
                tasks.append({"seed": seed, "objective": objective, "policy_id": spec.policy_id, "output_dir": directory})
    return tasks


def evaluation_tasks(study: Study, root: Path, campaign: dict, seeds: list[int], *, control: bool = False):
    """Evaluations of the given training seeds on every bank and objective.

    Args:
        study: Study
            Study hooks.
        root: Path
            Campaign directory.
        campaign: dict
            Campaign record.
        seeds: list[int]
            Training seeds to evaluate.
        control: bool
            Clean-control evaluations under the assumed model, written to ``evaluations/control``.

    Returns:
        Iterator[dict]
            Seed, bank, objective, deployed configuration, ordered checkpoint directories and output directory.
    """
    evaluations = root / "evaluations" / "control" if control else root / "evaluations"
    for seed in seeds:
        deployments = {}
        for objective in campaign["objectives"]:
            config = read_config(study, root / "config.toml", seed=seed, objective=objective)
            deployments[objective] = deployment(study, config, control=control)
        directory = root / "checkpoints" / str(seed)
        for bank in campaign["evaluation_seeds"]:
            for objective, (config, specs) in deployments.items():
                checkpoints = {spec.policy_id: directory / checkpoint_name(spec, objective) for spec in specs}
                output = evaluations / objective / f"seed_{seed}" / f"bank_{bank}"
                yield {"seed": seed, "bank": bank, "objective": objective, "config": config, "checkpoints": checkpoints, "output_dir": output}


def sbatch_script(study: Study, root: Path, slurm: dict, stage: str) -> str:
    """Slurm batch script running one campaign stage from the frozen source; its arguments pass to the action."""
    resources = slurm[stage]
    env = {**STAGE_ENV[stage], "JAX_PLATFORMS": "cuda" if resources["gpus"] else "cpu"}
    if stage == "train":
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(resources["memory_fraction"])
    action = {
        "train": 'train --worker "$SLURM_ARRAY_TASK_ID"',
        "evaluate": 'evaluate --seed-index "$SLURM_ARRAY_TASK_ID"',
        "report": "report",
    }[stage]
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --account={slurm['account']}",
        f"#SBATCH --partition={slurm['partition']}",
        *([f"#SBATCH --gres=gpu:{resources['gpus']}"] if resources["gpus"] else []),
        f"#SBATCH --cpus-per-task={resources['cpus']}",
        f"#SBATCH --mem={resources['memory']}",
        f"#SBATCH --time={resources['time']}",
        f"#SBATCH --job-name={study.BENCHMARK}-{stage}",
        "#SBATCH --open-mode=append",
        "set -euo pipefail",
        f"cd {shlex.quote(str(root / 'source'))}",
        *(f"export {name}={shlex.quote(value)}" for name, value in env.items()),
        f'exec {shlex.quote(slurm["python"])} -m {MODULE} {action} --campaign {shlex.quote(str(root))} "$@"',
    ]
    return "\n".join(lines) + "\n"


def prepare(study: Study, root: Path | str, config_path: Path | str, slurm_path: Path | str) -> dict:
    """Freeze the source, configuration, task list and Slurm scripts of a new campaign.

    Args:
        study: Study
            Study hooks.
        root: Path | str
            New campaign directory.
        config_path: Path | str
            Study configuration with a ``campaign`` section; copied verbatim.
        slurm_path: Path | str
            Cluster settings.

    Returns:
        dict
            Campaign directory and the numbers of training runs and evaluations.
    """
    root, config_path = Path(root).resolve(), Path(config_path)
    config = read_config(study, config_path)
    settings = campaign_settings(config)
    seeds = _seeds(config["experiment"]["seeds"], "experiment.seeds")
    slurm = slurm_settings(slurm_path)
    trainings = training_tasks(study, config_path, settings, seeds)
    num_workers = min(slurm["max_gpus"], len(trainings))
    root.mkdir(parents=True, exist_ok=False)
    source = root / "source"
    for name in (*SOURCE, f"experiments/studies/{study_name(study)}"):
        path = REPOSITORY_ROOT / name
        if path.is_dir():
            shutil.copytree(path, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, source / name)
    shutil.copy2(config_path, root / "config.toml")
    campaign = {
        "schema_version": 1,
        "study": study_name(study),
        "root": str(root),
        "training_seeds": seeds,
        **settings,
        "slurm": slurm,
        "trainings": trainings,
        "workers": [list(range(i, len(trainings), num_workers)) for i in range(num_workers)],
    }
    write_json(root / "campaign.json", campaign)
    (root / "slurm").mkdir()
    for stage in ("train", "evaluate", "report"):
        (root / "slurm" / f"{stage}.sbatch").write_text(sbatch_script(study, root, slurm, stage))
    (root / "logs").mkdir()
    protected = [root / "campaign.json", root / "config.toml", *sorted((root / "slurm").iterdir())]
    protected += sorted(path for path in source.rglob("*") if path.is_file())
    write_json(root / "checksums.json", {str(path.relative_to(root)): file_hash(path) for path in protected})
    evaluations = len(seeds) * len(settings["evaluation_seeds"]) * len(settings["objectives"])
    return {"campaign": str(root), "trainings": len(trainings), "evaluations": evaluations}


def load_campaign(root: Path) -> dict:
    """Verify a prepared campaign's checksums and load its record.

    Args:
        root: Path
            Campaign directory.

    Returns:
        dict
            Campaign record.
    """
    _require((root / "checksums.json").is_file(), f"not a prepared campaign: {root}")
    verify_checksums(root)
    campaign = json.loads((root / "campaign.json").read_text())
    _require(Path(campaign["root"]) == root, "campaign was moved; prepare a new campaign at its destination")
    return campaign


def _complete(directory: Path) -> bool:
    """Whether an output exists and is complete; partial outputs need inspection before a retry."""
    if not directory.exists():
        return False
    if not (directory / "_SUCCESS").is_file():
        raise RuntimeError(f"incomplete output needs inspection before retry: {directory}")
    verify_checksums(directory)
    return True


def _run(root: Path, stage: str, command: list[str], log: str) -> int:
    """Run a stage command from the frozen source in the stage environment, appending to a log."""
    with (root / "logs" / log).open("a") as stream:
        return subprocess.run(
            command, cwd=root / "source", env={**os.environ, **STAGE_ENV[stage]}, stdout=stream, stderr=subprocess.STDOUT
        ).returncode


def train(study: Study, root: Path, campaign: dict, *, worker: int | None = None) -> None:
    """Train every policy, or one Slurm worker's share, skipping verified completed checkpoints.

    Args:
        study: Study
            Study hooks.
        root: Path
            Campaign directory.
        campaign: dict
            Campaign record.
        worker: int | None
            Worker index; its trainings share one GPU. All trainings run one at a time by default.
    """
    tasks = campaign["trainings"]
    indices = range(len(tasks)) if worker is None else campaign["workers"][worker]
    parallel = 1 if worker is None else campaign["slurm"]["train"]["trainings_per_gpu"]

    def run(index):
        task = tasks[index]
        output = root / task["output_dir"]
        config = read_config(study, root / "config.toml", seed=task["seed"], objective=task["objective"])
        if _complete(output):
            spec = {spec.policy_id: spec for spec in configured_policy_specs(study, config)}[task["policy_id"]]
            record = json.loads((output / "results.json").read_text())
            check_training_record(study, config, spec, record, source=output)
            _require(record["config"] == config, f"completed checkpoint differs from the campaign: {output}")
            return 0
        command = [
            sys.executable, "-m", "experiments.train",
            "--study", campaign["study"],
            "--config", str(root / "config.toml"),
            "--seed", str(task["seed"]),
            "--objective", task["objective"],
            "--policy-id", task["policy_id"],
            "--output-dir", str(output),
        ]  # fmt: skip
        code = _run(root, "train", command, f"train_{index:03d}.out")
        print(json.dumps({"training": index, "output_dir": str(output), "exit_code": code}), flush=True)
        return code

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        failures = sum(code != 0 for code in pool.map(run, indices))
    if failures:
        raise RuntimeError(f"{failures} trainings failed; inspect the logs before restarting")


def evaluate(study: Study, root: Path, campaign: dict, *, seed_index: int | None = None, control: bool = False) -> None:
    """Evaluate every training seed, or one, on all banks and objectives, skipping verified completed evaluations.

    Args:
        study: Study
            Study hooks.
        root: Path
            Campaign directory.
        campaign: dict
            Campaign record.
        seed_index: int | None
            Index of the one training seed to evaluate; all by default.
        control: bool
            Clean-control evaluations under the assumed model instead of the truth.
    """
    seeds = campaign["training_seeds"] if seed_index is None else [campaign["training_seeds"][seed_index]]
    for task in evaluation_tasks(study, root, campaign, seeds, control=control):
        output = task["output_dir"]
        if _complete(output):
            meta = json.loads((output / "metadata.json").read_text())
            _require(
                meta["config"] == task["config"]
                and meta["evaluation_seed"] == task["bank"]
                and meta["split"] == campaign["split"]
                and [policy["policy_id"] for policy in meta["policies"]] == list(task["checkpoints"])
                and all(
                    meta["checkpoints"][policy_id]["policy_sha256"] == file_hash(path / "policy.pkl")
                    for policy_id, path in task["checkpoints"].items()
                ),
                f"completed evaluation differs from the campaign: {output}",
            )
            continue
        command = [
            sys.executable, "-m", "experiments.evaluate",
            "--study", campaign["study"],
            "--config", str(root / "config.toml"),
            "--seed", str(task["seed"]),
            "--objective", task["objective"],
            "--checkpoint-dir", str(root / "checkpoints" / str(task["seed"])),
            "--evaluation-seed", str(task["bank"]),
            "--split", campaign["split"],
            *(["--control"] if control else []),
            "--output-dir", str(output),
        ]  # fmt: skip
        log = f"evaluate_{'control_' if control else ''}{task['objective']}_seed_{task['seed']}_bank_{task['bank']}.out"
        code = _run(root, "evaluate", command, log)
        print(json.dumps({"evaluation": str(output), "exit_code": code}), flush=True)
        if code:
            raise RuntimeError(f"evaluation failed; see logs/{log}")


def report(study: Study, root: Path, campaign: dict) -> None:
    """Write the mean and lower-tail reports of each objective, skipping verified completed ones.

    Args:
        study: Study
            Study hooks.
        root: Path
            Campaign directory.
        campaign: dict
            Campaign record.
    """
    seeds, banks = campaign["training_seeds"], campaign["evaluation_seeds"]
    options = {"draws": campaign["bootstrap_draws"], "bootstrap_seed": campaign["bootstrap_seed"]}
    for objective in campaign["objectives"]:
        output = root / "reports" / objective
        if _complete(output / "mean") and _complete(output / "cvar"):
            continue
        directories = [root / "evaluations" / objective / f"seed_{s}" / f"bank_{b}" for s in seeds for b in banks]
        matched = matched_scores(study, directories, expected_seeds=seeds, expected_banks=banks)
        if not _complete(output / "mean"):
            write_report(study, aggregate(study, matched, **options), output / "mean")
        if not _complete(output / "cvar"):
            analyze(study, matched, output / "cvar", **options)


def submit(root: Path, campaign: dict, *, control: bool = False, dry_run: bool = False) -> dict:
    """Submit the training, evaluation and report jobs to Slurm, each after the previous one succeeds.

    Args:
        root: Path
            Campaign directory.
        campaign: dict
            Campaign record.
        control: bool
            Submit only the clean-control evaluations, which need every training complete.
        dry_run: bool
            Return the ``sbatch`` commands, with placeholder dependencies, without submitting them.

    Returns:
        dict
            Submission record.
    """
    path = root / ("control_submission.json" if control else "submission.json")
    if path.exists():
        raise FileExistsError("campaign already has a submission record; do not submit duplicate jobs")
    cap = campaign["slurm"]["max_gpus"]
    evaluations = f"0-{len(campaign['training_seeds']) - 1}%{cap}"
    if control:
        # Slurm forgets finished jobs, so clean controls follow completed training instead of a job dependency.
        _require(
            all(_complete(root / task["output_dir"]) for task in campaign["trainings"]),
            "clean-control evaluations need every training complete",
        )
        stages = (("evaluate", evaluations, None),)
    else:
        stages = (
            ("train", f"0-{len(campaign['workers']) - 1}%{cap}", None),
            ("evaluate", evaluations, "train"),
            ("report", None, "evaluate"),
        )
    record = {"status": "submitting", "jobs": {}, "commands": {}}
    if not dry_run:
        with path.open("x") as stream:
            json.dump(record, stream)
    for stage, array, after in stages:
        log = f"{stage}_%A_%a.out" if array else f"{stage}_%j.out"
        command = ["sbatch", "--parsable", f"--chdir={root / 'source'}", f"--output={root / 'logs' / log}"]
        if array:
            command.append(f"--array={array}")
        if after:
            command.append(f"--dependency=afterok:{record['jobs'].get(after, after.upper() + '_JOB')}")
        command.append(str(root / "slurm" / f"{stage}.sbatch"))
        if control:
            command.append("--control")
        record["commands"][stage] = command
        if dry_run:
            continue
        response = subprocess.check_output(command, text=True).strip()
        job = response.split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"unexpected sbatch response: {response}")
        record["jobs"][stage] = job
        write_json(path, record)
    record["status"] = "dry run" if dry_run else "submitted"
    if not dry_run:
        write_json(path, record)
    return record


def main(argv: list[str] | None = None):
    """Run one campaign action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate", "report", "submit"))
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--study", choices=STUDIES, help="prepare: study of the new campaign")
    parser.add_argument("--config", type=Path, help="prepare: study configuration; the study's config.toml by default")
    parser.add_argument("--slurm", type=Path, default=DEFAULT_SLURM, help="prepare: cluster settings")
    parser.add_argument("--worker", type=int, help="train: run one Slurm worker's trainings")
    parser.add_argument("--seed-index", type=int, help="evaluate: evaluate one training seed")
    parser.add_argument("--control", action="store_true", help="evaluate, submit: clean-control evaluations")
    parser.add_argument("--dry-run", action="store_true", help="submit: print the sbatch commands only")
    args = parser.parse_args(argv)
    root = args.campaign.resolve()
    for option, action in (("study", "prepare"), ("config", "prepare"), ("worker", "train"), ("seed_index", "evaluate")):
        if getattr(args, option) is not None and args.action != action:
            parser.error(f"--{option.replace('_', '-')} applies only to {action}")
    if args.control and args.action not in ("evaluate", "submit"):
        parser.error("--control applies only to evaluate and submit")
    if args.dry_run and args.action != "submit":
        parser.error("--dry-run applies only to submit")
    if args.action == "prepare":
        if args.study is None:
            parser.error("prepare requires --study")
        study = load_study(args.study)
        result = prepare(study, root, args.config or study.DEFAULT_CONFIG, args.slurm)
        print(json.dumps(result, indent=2))
        return result
    campaign = load_campaign(root)
    if Path(__file__).resolve() != root / "source" / "experiments" / "campaign.py":
        # Every action after preparation runs the campaign's frozen implementation.
        arguments = sys.argv[1:] if argv is None else list(argv)
        command = [sys.executable, "-m", MODULE, *arguments, "--campaign", str(root)]
        return subprocess.run(command, cwd=root / "source", check=True).returncode
    study = load_study(campaign["study"])
    if args.action == "train":
        _require(args.worker is None or 0 <= args.worker < len(campaign["workers"]), "worker index outside schedule")
        return train(study, root, campaign, worker=args.worker)
    if args.action == "evaluate":
        _require(
            args.seed_index is None or 0 <= args.seed_index < len(campaign["training_seeds"]),
            "seed index outside the training seeds",
        )
        return evaluate(study, root, campaign, seed_index=args.seed_index, control=args.control)
    if args.action == "report":
        return report(study, root, campaign)
    result = submit(root, campaign, control=args.control, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
