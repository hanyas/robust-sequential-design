"""Prepare, submit and run a frozen CES campaign with compact Slurm arrays."""

from __future__ import annotations

import argparse
import copy
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import fingerprint
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.tasks import training_task
from experiments.studies.ces_contamination.study import CAMPAIGN_ROOT
from experiments.studies.ces_contamination.study import DEFAULT_CONFIG
from experiments.studies.ces_contamination.study import configured_policy_specs
from experiments.studies.ces_contamination.study import model_settings
from experiments.studies.ces_contamination.study import read_config

MODULE = "experiments.studies.ces_contamination.campaign"
REMOTE_PYTHON = "/home/habduls/.miniconda3/envs/rsed-cuda12/bin/python"


def validate_campaign(config):
    """Check the campaign section and its consistency with the study configuration.

    Args:
        config
            Study configuration with a ``campaign`` section.
    """
    settings = config["campaign"]
    for name, values in (
        ("training seeds", config["experiment"]["seeds"]),
        ("evaluation seeds", settings["evaluation_seeds"]),
    ):
        if (
            not values
            or len(set(values)) != len(values)
            or any(type(s) is not int or not 0 <= s < 2**32 for s in values)
        ):
            raise ValueError(f"{name} must be unique unsigned integers")
    objectives = settings["objectives"]
    if not objectives or len(set(objectives)) != len(objectives) or set(objectives) - {"sibson", "arimoto"}:
        raise ValueError("campaign objectives must be a nonempty unique selection of Sibson and Arimoto")
    by_objective = settings.get("alphas_by_objective", {})
    if set(by_objective) - set(objectives):
        raise ValueError("alpha overrides must name a configured objective")
    for objective in objectives:
        selected = copy.deepcopy(config)
        selected["experiment"]["robust_alphas"] = by_objective.get(objective, config["experiment"]["robust_alphas"])
        if len(configured_policy_specs(selected)) <= 2:
            raise ValueError("each objective requires at least one robust alpha")
    if settings["conditions"] not in (["binary"], ["binary", "control"]):
        raise ValueError("campaign requires binary truth; clean controls are optional")
    if config["truth"].get("rating_num_levels") != 2 or config["model"].get("rating_num_levels", 0) != 0:
        raise ValueError("campaign compares continuous assumed ratings with binary truth")
    if type(settings["max_gpus"]) is not int or not 1 <= settings["max_gpus"] <= 6:
        raise ValueError("max_gpus must lie in [1,6]")
    if settings["trainings_per_gpu"] not in (1, 2):
        raise ValueError("trainings_per_gpu must be 1 or 2")
    if config["evaluation"]["evaluation_seed"] in settings["evaluation_seeds"]:
        raise ValueError("fixed evaluation banks must differ from the exploratory seed")
    if not config["evaluation"]["enable_x64"] or config["evaluation"].get("stochastic", False):
        raise ValueError("campaign requires float64 and deterministic deployment")


def baseline_recipe(config):
    """Settings that must match for an alpha-one baseline to be reused.

    Args:
        config
            Study configuration.

    Returns:
        dict
            Training, inference, network, entropy, callback and checkpoint sections with the canonical
            model and truth settings.
    """
    return {
        **{
            name: config[name]
            for name in ("training", "inference", "policy", "critic", "entropy", "callback", "checkpoint")
        },
        "model": model_settings(config["model"]),
        "truth": model_settings(config["truth"]),
    }


def reused_baselines(config, campaigns):
    """Bind to existing baseline tasks, including ones still queued for training.

    Args:
        config
            Study configuration.
        campaigns
            Prepared campaign directories to reuse from.

    Returns:
        dict
            Nominal and oracle tasks keyed by (seed, role).
    """
    selected = {}
    for root in campaigns:
        _, manifest = read_campaign(root)
        for task in manifest["tasks"]:
            if task["role"] not in ("nominal", "oracle") or task["seed"] not in config["experiment"]["seeds"]:
                continue
            key = (task["seed"], task["role"])
            if key in selected:
                raise ValueError(f"duplicate reused baseline for {key}")
            previous = read_config(task["config_path"])
            if task["alpha"] != 1 or baseline_recipe(previous) != baseline_recipe(config):
                raise ValueError(f"reused baseline training recipe differs: {task['output_dir']}")
            selected[key] = task
    if campaigns:
        required = {(seed, role) for seed in config["experiment"]["seeds"] for role in ("nominal", "oracle")}
        if set(selected) != required:
            raise ValueError(f"missing reused baselines: {sorted(required - set(selected))}")
    return selected


def prepare(output: Path, config_path: Path, reuse_baselines_from=()):
    """Freeze the source, configurations, task manifest and Slurm scripts of a new campaign.

    Args:
        output: Path
            New campaign directory.
        config_path: Path
            Study configuration with a ``campaign`` section.
        reuse_baselines_from
            Prepared campaigns whose nominal and oracle tasks are reused.

    Returns:
        dict
            Campaign path and the numbers of training runs and evaluation tasks.
    """
    config = read_config(config_path)
    validate_campaign(config)
    reuse_baselines_from = [Path(path).resolve() for path in reuse_baselines_from]
    baselines = reused_baselines(config, reuse_baselines_from)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    repository = Path(__file__).resolve().parents[3]
    source = output / "source"
    for name in ("robayesed", "experiments/shared", "experiments/studies/ces_contamination"):
        shutil.copytree(repository / name, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in (
        "experiments/__init__.py",
        "experiments/studies/__init__.py",
        "experiments/plan.py",
        "experiments/run.py",
        "pyproject.toml",
    ):
        if (repository / name).is_file():
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repository / name, source / name)
    checksums = {str(p.relative_to(source)): file_hash(p) for p in sorted(source.rglob("*")) if p.is_file()}
    write_json(output / "source_checksums.json", checksums)
    config_text = config_path.read_text()
    for objective in config["campaign"]["objectives"]:
        text, count = re.subn(
            r'^objective\s*=\s*"[^"]+"', f'objective = "{objective}"', config_text, count=1, flags=re.M
        )
        if count != 1:
            raise ValueError("config must explicitly declare experiment.objective")
        alphas = config["campaign"].get("alphas_by_objective", {}).get(objective, config["experiment"]["robust_alphas"])
        text, count = re.subn(
            r"^robust_alphas\s*=.*$", f"robust_alphas = {json.dumps(alphas)}", text, count=1, flags=re.M
        )
        if count != 1:
            raise ValueError("config must explicitly declare experiment.robust_alphas")
        text = re.sub(r"^wandb_group\s*=.*$", f'wandb_group = "ces-{output.name}"', text, flags=re.M)
        (output / f"config_{objective}.toml").write_text(text)
    tasks, paths = [], {}
    for seed in config["experiment"]["seeds"]:
        paths[str(seed)] = {objective: {} for objective in config["campaign"]["objectives"]}
        for objective in config["campaign"]["objectives"]:
            cfg_path = output / f"config_{objective}.toml"
            cfg = read_config(cfg_path)
            for spec in configured_policy_specs(cfg):
                if spec.alpha == 1 and baselines:
                    paths[str(seed)][objective][spec.policy_id] = baselines[seed, spec.role]["output_dir"]
                    continue
                first_objective = config["campaign"]["objectives"][0]
                if objective != first_objective and spec.alpha == 1:
                    paths[str(seed)][objective][spec.policy_id] = paths[str(seed)][first_objective][spec.policy_id]
                    continue
                name = spec.policy_id if spec.alpha == 1 else f"{objective}_alpha_{str(spec.alpha).replace('.', 'p')}"
                task = training_task(
                    study="ces_contamination",
                    config=cfg_path,
                    campaign=output,
                    seed=seed,
                    role=spec.role,
                    alpha=spec.alpha,
                    policy_id=name,
                    scenario="binary truth; shared alpha=1 baselines",
                    arguments=["--seed", str(seed), "--policy-id", spec.policy_id],
                )
                tasks.append(task.record())
                paths[str(seed)][objective][spec.policy_id] = task.output_dir
    plan = {
        "training_seeds": config["experiment"]["seeds"],
        "evaluation_seeds": config["campaign"]["evaluation_seeds"],
        "objectives": config["campaign"]["objectives"],
        "alphas": config["experiment"]["robust_alphas"],
        "alphas_by_objective": {
            objective: read_config(output / f"config_{objective}.toml")["experiment"]["robust_alphas"]
            for objective in config["campaign"]["objectives"]
        },
        "conditions": config["campaign"]["conditions"],
        "evaluation": config["evaluation"],
        "max_gpus": config["campaign"]["max_gpus"],
        "trainings_per_gpu": config["campaign"]["trainings_per_gpu"],
        "bootstrap_seed": config["campaign"]["bootstrap_seed"],
        "excluded_training_seeds": [],
        "split": "fresh",
        "note": "Complete crossed evaluation. No missing policies or automatic seed exclusions. Fresh is a split label, not proof against previous inspection.",
    }
    workers = [list(range(i, len(tasks), plan["max_gpus"])) for i in range(plan["max_gpus"])]
    write_json(
        output / "manifest.json",
        dict(
            schema_version=1,
            study="ces_contamination",
            campaign=output.name,
            repository_root=str(source),
            tasks=tasks,
            tasks_sha256=fingerprint(tasks),
        ),
    )
    write_json(output / "evaluation_checkpoints.json", paths)
    if baselines:
        write_json(
            output / "reused_baselines.json",
            {"campaigns": list(map(str, reuse_baselines_from)), "tasks": list(baselines.values())},
        )
    write_json(output / "evaluation_plan.json", plan)
    write_json(output / "training_workers.json", workers)
    (output / "logs").mkdir()
    for stage, body in scripts(output, plan).items():
        (output / f"{stage}.sbatch").write_text(body)
    protected = [
        "manifest.json",
        "evaluation_checkpoints.json",
        "evaluation_plan.json",
        "training_workers.json",
        "source_checksums.json",
        *(f"config_{objective}.toml" for objective in config["campaign"]["objectives"]),
        "train.sbatch",
        "evaluate.sbatch",
        "report.sbatch",
        *(["reused_baselines.json"] if baselines else []),
    ]
    write_json(output / "campaign_checksums.json", {name: file_hash(output / name) for name in protected})
    (output / "README.md").write_text(
        f"# CES campaign: {output.name}\n\n{len(tasks)} fresh training runs, "
        f"{len(plan['training_seeds'])} training seeds × {len(plan['evaluation_seeds'])} fixed evaluation banks.\n\n"
        "See submission.json for launch status; preparation alone submits no jobs.\n\n"
        "Run from this directory's frozen source after checking the configuration:\n\n"
        f"```sh\ncd {source}\n{REMOTE_PYTHON} -m {MODULE} submit --campaign {output}\n```\n\n"
        "Submission creates one or two compact training arrays, one evaluation task per training seed, and one CPU report job. "
        "Workers use free slots immediately; remaining workers wait for existing GPU jobs so the total stays at six or fewer. "
        "Incomplete training blocks evaluation; there is no automatic exclusion of failed seeds.\n"
        + (
            f"\n{len(baselines)} nominal/oracle checkpoints are reused from the campaigns in reused_baselines.json; "
            "they must finish before evaluation.\n"
            if baselines else ""
        )
    )
    return {"campaign": str(output), "training_runs": len(tasks), "evaluation_seed_tasks": len(plan["training_seeds"])}


def scripts(root, plan):
    """Slurm batch scripts of the train, evaluate and report stages.

    Args:
        root
            Campaign directory.
        plan
            Evaluation plan.

    Returns:
        dict
            Script text keyed by stage.
    """
    common = f"""set -euo pipefail
campaign={str(root)!r}
cd "$campaign/source"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
test "$SLURM_JOB_PARTITION" = delta
"""
    result = {}
    for stage, cpus, memory, gpu in (("train", 16, "96G", 1), ("evaluate", 8, "48G", 1), ("report", 4, "24G", 0)):
        header = f"""#!/usr/bin/env bash
#SBATCH --account=deltausers
#SBATCH --partition=delta
#SBATCH --gres=gpu:{gpu}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={memory}
#SBATCH --time={"1-00:00:00" if gpu else "00:30:00"}
#SBATCH --job-name=ces-{stage}
#SBATCH --open-mode=append
"""
        env = "export JAX_PLATFORMS=cuda\n" if gpu else "export JAX_PLATFORMS=cpu\n"
        env += f'export JAX_ENABLE_X64={"false" if stage == "train" else "true"}\n'
        if stage == "train":
            env += "export XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 WANDB_MODE=online\n"
        action = {
            "train": 'train_worker --index "$SLURM_ARRAY_TASK_ID"',
            "evaluate": 'evaluate_seed --index "$SLURM_ARRAY_TASK_ID"',
            "report": "report",
        }[stage]
        result[stage] = header + common + env + f'exec {REMOTE_PYTHON} -m {MODULE} {action} --campaign "$campaign"\n'
    return result


def read_campaign(root):
    """Verify a prepared campaign's checksums and load its plan and manifest.

    Args:
        root
            Campaign directory.

    Returns:
        tuple[dict, dict]
            Evaluation plan and validated launch manifest.
    """
    root = root.resolve()
    for name, expected in json.loads((root / "campaign_checksums.json").read_text()).items():
        if file_hash(root / name) != expected:
            raise ValueError(f"campaign file changed after preparation: {name}")
    for name, expected in json.loads((root / "source_checksums.json").read_text()).items():
        if file_hash(root / "source" / name) != expected:
            raise ValueError(f"campaign source changed after preparation: {name}")
    from experiments.run import load_plan

    manifest = load_plan(root / "manifest.json")
    reused = root / "reused_baselines.json"
    if reused.exists():
        for task in json.loads(reused.read_text())["tasks"]:
            if file_hash(Path(task["config_path"])) != task["config_sha256"]:
                raise ValueError(f"reused baseline configuration changed: {task['config_path']}")
    if Path(manifest["repository_root"]) != root / "source":
        raise ValueError("campaign was moved; prepare a new campaign at its execution destination")
    plan = json.loads((root / "evaluation_plan.json").read_text())
    exclusions = set()
    for item in plan.get("evaluation_exclusions", []):
        key = (item["objective"], item["training_seed"], item["policy_id"])
        if (
            item["objective"] not in plan["objectives"]
            or item["training_seed"] not in plan["training_seeds"]
            or item["policy_id"] != "robust_0p1"
            or not item.get("reason")
            or key in exclusions
        ):
            raise ValueError(f"invalid explicit alpha=0.1 evaluation exclusion: {item}")
        exclusions.add(key)
    abandoned = plan.get("abandoned_training_task_indices", [])
    if len(set(abandoned)) != len(abandoned) or any(
        type(index) is not int or not 0 <= index < len(manifest["tasks"])
        or manifest["tasks"][index]["alpha"] != 0.1 for index in abandoned
    ):
        raise ValueError("abandoned training tasks must identify alpha=0.1 policies")
    return plan, manifest


def require_gpu():
    """Fail unless the process sees exactly one GPU of a Slurm ``delta`` allocation."""
    import jax

    devices = jax.devices()
    if os.environ.get("SLURM_JOB_PARTITION") != "delta" or len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"expected one allocated delta GPU, got {devices}")


def completed_checkpoint(task):
    """Check whether a planned training task already has its final checkpoint.

    Args:
        task
            Task record from the launch manifest.

    Returns:
        bool
            False when the output directory is absent; incomplete or mismatched checkpoints raise.
    """
    directory = Path(task["output_dir"])
    if not directory.exists():
        return False
    if not (directory / "_SUCCESS").is_file():
        raise RuntimeError(f"incomplete checkpoint needs inspection before retry: {directory}")
    verify_checksums(directory)
    meta = json.loads((directory / "results.json").read_text())
    config = read_config(task["config_path"])
    config["experiment"]["seed"] = task["seed"]
    if (
        meta["config"] != config
        or meta["checkpoint_kind"] != "final"
        or meta["epoch"] != config["training"]["num_learning_epochs"]
        or meta["alpha"] != task["alpha"]
        or meta["role"] != task["role"]
        or meta["training_seed"] != task["seed"]
    ):
        raise ValueError(f"completed checkpoint does not match planned task: {directory}")
    return True


def train_worker(root, index, dry_run=False):
    """Run one GPU worker's share of the training tasks.

    Args:
        root
            Campaign directory.
        index
            Worker index.
        dry_run
            Print the commands instead of running them.
    """
    plan, manifest = read_campaign(root)
    workers = json.loads((root / "training_workers.json").read_text())
    if not 0 <= index < len(workers):
        raise ValueError("worker index outside schedule")
    if not dry_run:
        require_gpu()

    def run(task_index):
        task = manifest["tasks"][task_index]
        if task_index in plan.get("abandoned_training_task_indices", []):
            print(json.dumps({"task_index": task_index, "status": "abandoned_by_user"}), flush=True)
            return 0
        command = [sys.executable, "-m", task["module"], *task["arguments"]]
        if dry_run:
            print(json.dumps({"task_index": task_index, "command": command}))
            return 0
        try:
            if completed_checkpoint(task):
                return 0
            with (root / "logs" / f"training_task_{task_index:03d}.out").open("a") as stream:
                code = subprocess.run(command, cwd=root / "source", stdout=stream, stderr=subprocess.STDOUT).returncode
            print(json.dumps({"task_index": task_index, "exit_code": code}), flush=True)
            return code
        except Exception as exc:
            print(json.dumps({"task_index": task_index, "error": str(exc)}), flush=True)
            return 1

    with ThreadPoolExecutor(max_workers=plan["trainings_per_gpu"]) as pool:
        failures = sum(code != 0 for code in pool.map(run, workers[index]))
    if failures:
        raise RuntimeError(f"{failures} training tasks failed; inspect logs before restarting")


def evaluation_commands(root, seed, plan):
    """Evaluation commands of one training seed over conditions, banks and objectives.

    Args:
        root
            Campaign directory.
        seed
            Training seed.
        plan
            Evaluation plan.

    Returns:
        Iterator[tuple]
            Command, output directory, objective, condition, bank, selected policies and checkpoint paths.
    """
    paths = json.loads((root / "evaluation_checkpoints.json").read_text())[str(seed)]
    for condition in plan["conditions"]:
        for bank in plan["evaluation_seeds"]:
            for objective in plan["objectives"]:
                alphas = plan.get("alphas_by_objective", {}).get(objective, plan["alphas"])
                selected = ["nominal"] + ["robust_" + str(a).replace(".", "p") for a in alphas]
                if condition == "binary":
                    selected.append("oracle")
                excluded = {
                    item["policy_id"] for item in plan.get("evaluation_exclusions", [])
                    if item["objective"] == objective and item["training_seed"] == seed
                }
                selected = [name for name in selected if name not in excluded]
                output = root / "evaluations" / objective / condition / f"seed_{seed}" / f"bank_{bank}"
                command = [
                    sys.executable,
                    "-m",
                    "experiments.studies.ces_contamination.evaluate",
                    "--config",
                    str(root / f"config_{objective}.toml"),
                    "--seed",
                    str(seed),
                    "--checkpoint-root",
                    str(root),
                    "--output-dir",
                    str(output),
                    "--evaluation-seed",
                    str(bank),
                    "--split",
                    plan["split"],
                ]
                if condition == "control":
                    command.append("--control")
                for name in selected:
                    command += ["--policy-id", name, "--checkpoint", f"{name}={paths[objective][name]}"]
                yield command, output, objective, condition, bank, selected, paths[objective]


def evaluate_seed(root, index, dry_run=False):
    """Run, or verify when complete, every evaluation of one training seed.

    Args:
        root
            Campaign directory.
        index
            Index into the training seeds.
        dry_run
            Print the commands instead of running them.
    """
    plan, manifest = read_campaign(root)
    if not 0 <= index < len(plan["training_seeds"]):
        raise ValueError("evaluation index outside training seed list")
    seed = plan["training_seeds"][index]
    commands = list(evaluation_commands(root, seed, plan))
    if not dry_run:
        require_gpu()
        tasks = list(manifest["tasks"])
        reused = root / "reused_baselines.json"
        if reused.exists():
            tasks += json.loads(reused.read_text())["tasks"]
        required_paths = {paths[name] for _, _, _, _, _, selected, paths in commands for name in selected}
        for task in tasks:
            if task["seed"] == seed and task["output_dir"] in required_paths and not completed_checkpoint(task):
                raise RuntimeError(f"missing trained policy: {task['output_dir']}")
    for command, output, objective, condition, bank, selected, paths in commands:
        if dry_run:
            print(
                json.dumps(
                    {"seed": seed, "condition": condition, "bank": bank, "objective": objective, "command": command}
                )
            )
            continue
        if (output / "_SUCCESS").is_file():
            verify_checksums(output)
            meta = json.loads((output / "metadata.json").read_text())
            expected = read_config(root / f"config_{objective}.toml")
            expected["experiment"]["seed"] = seed
            if condition == "control":
                expected["truth"] = copy.deepcopy(expected["model"])
            if (
                meta["config"] != expected
                or meta["evaluation_seed"] != bank
                or meta["status"] != "complete"
                or meta["split"] != plan["split"]
                or [s["policy_id"] for s in meta["policies"]] != selected
            ):
                raise ValueError(f"completed evaluation differs from plan: {output}")
            for name in selected:
                if meta["checkpoints"][name]["policy_sha256"] != file_hash(Path(paths[name]) / "policy.pkl"):
                    raise ValueError(f"checkpoint changed since evaluation: {name}")
            print(json.dumps({"verified_existing": str(output)}), flush=True)
            continue
        if output.exists():
            raise RuntimeError(f"incomplete evaluation needs inspection before retry: {output}")
        subprocess.run(command, cwd=root / "source", check=True)


def report(root):
    """Aggregate each objective's evaluations and write the campaign comparison.

    Args:
        root
            Campaign directory.
    """
    from experiments.studies.ces_contamination.report import aggregate
    from experiments.studies.ces_contamination.report import write_report

    plan, _ = read_campaign(root)
    result_root = root / "reports"
    if result_root.exists():
        raise FileExistsError(result_root)
    results, partial_results = {}, {}
    for objective in plan["objectives"]:
        def directories_for(seeds):
            return [
                root / "evaluations" / objective / condition / f"seed_{seed}" / f"bank_{bank}"
                for condition in plan["conditions"]
                for seed in seeds
                for bank in plan["evaluation_seeds"]
            ]

        exclusions = [item for item in plan.get("evaluation_exclusions", []) if item["objective"] == objective]
        partial_policies = {item["policy_id"] for item in exclusions}
        selected = None
        if partial_policies:
            alphas = plan.get("alphas_by_objective", {}).get(objective, plan["alphas"])
            selected = ["nominal", "oracle"] + [
                "robust_" + str(alpha).replace(".", "p") for alpha in alphas
                if "robust_" + str(alpha).replace(".", "p") not in partial_policies
            ]
        common = dict(
            expected_banks=plan["evaluation_seeds"], require_oracle=True,
            conditions=plan["conditions"], draws=plan["evaluation"]["bootstrap_draws"],
            bootstrap_seed=plan["bootstrap_seed"],
        )
        results[objective] = aggregate(
            directories_for(plan["training_seeds"]),
            expected_seeds=plan["training_seeds"],
            policy_ids=selected, **common,
        )
        if exclusions:
            results[objective]["evaluation_exclusions"] = exclusions
        for name in sorted(partial_policies):
            excluded_seeds = {item["training_seed"] for item in exclusions if item["policy_id"] == name}
            seeds = [seed for seed in plan["training_seeds"] if seed not in excluded_seeds]
            if not seeds:
                continue
            result = aggregate(
                directories_for(seeds), expected_seeds=seeds,
                policy_ids=["nominal", name, "oracle"], **common,
            )
            result["evaluation_exclusions"] = [item for item in exclusions if item["policy_id"] == name]
            result["uncertainty_note"] += (
                " Partial-seed result: conditioned on successful training; failed alpha=0.1 policies are excluded."
            )
            partial_results[objective, name] = result
    for objective, result in results.items():
        write_report(result, result_root / objective)
    partial_rows = []
    for (objective, name), result in partial_results.items():
        write_report(result, result_root / objective / "partial" / name)
        partial_rows += [
            {"objective": objective, "training_seeds": result["training_seeds"],
             "training_seed_count": len(result["training_seeds"]), **row}
            for row in result["rows"] if row["policy_id"] == name
        ]
    if partial_rows:
        write_json(result_root / "partial_comparison.json", partial_rows)
    rows = [{"objective": objective, **row} for objective, result in results.items() for row in result["rows"]]
    write_json(result_root / "comparison.json", rows)
    lines = [
        "# CES campaign",
        "",
        "Binary-response truth; all results are finite-K true-model sPCE in nats.",
        "",
        "| Objective | Alpha | Gain over nominal | Oracle gap recovery |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        if row["condition"] == "binary" and row["policy_id"].startswith("robust_"):
            recovery = "undefined" if row["oracle_gap_recovery"] is None else f"{100 * row['oracle_gap_recovery']:.1f}%"
            lines.append(f"| {row['objective']} | {row['alpha']} | {row['gain_nats']:+.4f} | {recovery} |")
    lines += [
        "",
        "See each objective's report for crossed bootstrap intervals.",
    ]
    if "control" in plan["conditions"]:
        lines.append("Clean continuous controls may remain bank limited; interpret them as finite-K scores.")
    if plan.get("evaluation_exclusions"):
        lines.append("The main table retains all planned training seeds; alpha=0.1 is excluded from that table.")
    if partial_rows:
        lines.append("Available alpha=0.1 results are reported separately in partial_comparison.json, conditional on successful training.")
    (result_root / "RESULTS.md").write_text("\n".join(lines) + "\n")
    from experiments.shared.artifacts import mark_complete

    mark_complete(
        result_root, required=(
            "comparison.json", "RESULTS.md", *(f"{o}/summary.json" for o in plan["objectives"]),
            *(f"{o}/partial/{p}/summary.json" for o, p in partial_results),
            *(["partial_comparison.json"] if partial_rows else []),
        )
    )


def gpu_dependencies(queue_text):
    """Wait for every existing GPU job, including pending array tasks.

    Args:
        queue_text
            ``squeue`` output with one ``job_id|gres`` line per job.

    Returns:
        list[str]
            Sorted IDs of the jobs that request a GPU.
    """
    ids = set()
    for line in queue_text.splitlines():
        job_id, gres = line.split("|", 1)
        if re.search(r"gpu(?::[^,\s:]+)*:([1-9]\d*)", gres):
            if not job_id.isdigit():
                raise ValueError(f"unexpected Slurm array master ID: {job_id}")
            ids.add(job_id)
    return sorted(ids, key=int)


def reserved_gpu_count(queue_text):
    """Count all running and pending GPU requests; squeue -r expands arrays.

    Args:
        queue_text
            ``squeue -r`` output with one ``job_id|gres`` line per job.

    Returns:
        int
            Total number of requested GPUs.
    """
    total = 0
    for line in queue_text.splitlines():
        _, gres = line.split("|", 1)
        matches = re.findall(r"(?:^|,)gres/gpu(?::[^,\s:()]+)*:(\d+)", gres)
        if "gpu" in gres and not matches:
            raise ValueError(f"cannot determine GPU request: {gres}")
        total += sum(map(int, matches))
    return total


def submit(root, dry_run=False, after_jobs=()):
    """Submit the campaign's training, evaluation and report jobs to Slurm.

    Args:
        root
            Campaign directory.
        dry_run
            Return the ``sbatch`` commands without submitting them.
        after_jobs
            Slurm job IDs that must succeed before training starts.

    Returns:
        dict
            Submission record, or the planned commands for a dry run.
    """
    plan, _ = read_campaign(root)
    after_jobs = list(dict.fromkeys(str(job) for job in after_jobs))
    if any(not job.isdigit() for job in after_jobs):
        raise ValueError("after_jobs must contain numeric Slurm job IDs")
    if (root / "submission.json").exists():
        raise FileExistsError("campaign already has a submission record; do not submit duplicate jobs")
    queue = subprocess.check_output(["squeue", "-r", "-u", getpass.getuser(), "-h", "-o", "%F|%b"], text=True)
    dependencies = gpu_dependencies(queue)
    existing_gpus = reserved_gpu_count(queue)
    immediate = 0 if after_jobs else min(plan["max_gpus"], max(0, 6 - existing_gpus))
    start_dependencies = ["afterok:" + ":".join(after_jobs)] if after_jobs else []
    other_jobs = [job for job in dependencies if job not in after_jobs]
    if other_jobs:
        start_dependencies.append("afterany:" + ":".join(other_jobs))
    # Disjoint worker arrays avoid polling or throttle-update jobs. Even if all
    # old pending requests start, immediate CES workers still fit under six.
    stages = []
    if immediate:
        stages.append(("train", "train", f"0-{immediate-1}%{immediate}", None))
    if immediate < plan["max_gpus"]:
        stages.append(
            (
                "train_deferred" if immediate else "train",
                "train",
                f"{immediate}-{plan['max_gpus']-1}%{plan['max_gpus']-immediate}",
                ",".join(start_dependencies),
            )
        )
    stages += [
        ("evaluate", "evaluate", f"0-{len(plan['training_seeds'])-1}%{plan['max_gpus']}", "afterok:TRAIN_JOBS"),
        ("report", "report", None, "afterok:EVALUATE_JOB"),
    ]
    commands = []
    for name, stage, array, dependency in stages:
        command = ["sbatch", "--parsable", f"--chdir={root}/source", f"--output={root}/logs/{stage}_%A_%a.out"]
        if array:
            command.append(f"--array={array}")
        if dependency:
            command.append("--dependency=" + dependency)
        command.append(str(root / f"{stage}.sbatch"))
        commands.append((name, command))
    if dry_run:
        return {
            "commands": dict(commands),
            "existing_gpu_dependencies": dependencies,
            "existing_gpu_requests": existing_gpus,
            "immediate_workers": immediate,
            "after_successful_jobs": after_jobs,
        }
    record = {
        "status": "submitting",
        "existing_gpu_dependencies": dependencies,
        "existing_gpu_requests": existing_gpus,
        "immediate_workers": immediate,
        "after_successful_jobs": after_jobs,
        "jobs": {},
    }
    with (root / "submission.json").open("x") as stream:
        json.dump(record, stream, indent=2)
    training_jobs = []
    for stage, command in commands:
        command = [
            s.replace("TRAIN_JOBS", ":".join(training_jobs)).replace("EVALUATE_JOB", record["jobs"].get("evaluate", ""))
            for s in command
        ]
        output = subprocess.check_output(command, text=True).strip()
        job_id = output.split(";")[0]
        if not job_id.isdigit():
            raise RuntimeError(f"unexpected sbatch response: {output}")
        record["jobs"][stage] = job_id
        if stage.startswith("train"):
            training_jobs.append(job_id)
        write_json(root / "submission.json", record)
    record["status"] = "submitted"
    write_json(root / "submission.json", record)
    return record


def main(argv=None):
    """Run one campaign action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train_worker", "evaluate_seed", "report", "submit", "check"))
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN_ROOT / "binary_response")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--index", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--after-job", action="append", default=[], help="Submit only: start after this job succeeds")
    parser.add_argument(
        "--reuse-baselines-from", action="append", type=Path, default=[],
        help="Prepare only: reuse nominal/oracle tasks from this campaign",
    )
    args = parser.parse_args(argv)
    root = args.campaign.resolve()
    if args.action in ("train_worker", "evaluate_seed") and args.index is None:
        parser.error("worker actions require --index")
    if args.dry_run and args.action not in ("train_worker", "evaluate_seed", "submit"):
        parser.error("--dry-run applies to worker execution or submission")
    if args.after_job and args.action != "submit":
        parser.error("--after-job applies only to submission")
    if args.reuse_baselines_from and args.action != "prepare":
        parser.error("--reuse-baselines-from applies only to preparation")
    if args.action != "prepare":
        # Commands invoked from the working tree must still use the campaign's
        # frozen implementation for reporting, validation and orchestration.
        read_campaign(root)
        frozen = root / "source" / "experiments/studies/ces_contamination/campaign.py"
        if Path(__file__).resolve() != frozen:
            arguments = sys.argv[1:] if argv is None else argv
            subprocess.run(
                [sys.executable, "-m", MODULE, *arguments, "--campaign", str(root)], cwd=root / "source", check=True
            )
            return
    if args.action == "prepare":
        result = prepare(root, args.config, args.reuse_baselines_from)
    elif args.action == "train_worker":
        result = train_worker(root, args.index, args.dry_run)
    elif args.action == "evaluate_seed":
        result = evaluate_seed(root, args.index, args.dry_run)
    elif args.action == "report":
        result = report(root)
    elif args.action == "check":
        plan, manifest = read_campaign(root)
        result = {"training_runs": len(manifest["tasks"]), "evaluation_seed_tasks": len(plan["training_seeds"])}
    else:
        result = submit(root, args.dry_run, after_jobs=args.after_job)
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
