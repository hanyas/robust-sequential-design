"""Campaign preparation, task lists, frozen-source checks and Slurm submission of the campaign driver."""

import copy
import json
import shutil
import sys

import pytest

from experiments import campaign
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.study import STUDIES
from experiments.shared.study import load_study
from experiments.shared.study import read_config


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    study = load_study("location_bias")
    root = tmp_path_factory.mktemp("campaign") / "location"
    campaign.prepare(study, root, study.DEFAULT_CONFIG, campaign.DEFAULT_SLURM)
    return study, root, campaign.load_campaign(root)


def test_both_configs_share_the_campaign_shape():
    settings = [campaign.campaign_settings(read_config(load_study(name))) for name in STUDIES]
    assert {k: v for k, v in settings[0].items() if k != "split"} == {k: v for k, v in settings[1].items() if k != "split"}
    assert {s["split"] for s in settings} == {"exploratory", "fresh"}


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c.update(objectives=["shannon"]),
        lambda c: c.update(objectives=["sibson", "sibson"]),
        lambda c: c.update(evaluation_seeds=[1, 1]),
        lambda c: c.update(evaluation_seeds=[1]),
        lambda c: c.update(split="historical"),
        lambda c: c.update(bootstrap_draws=0),
        lambda c: c.update(conditions=["binary"]),
    ],
)
def test_invalid_campaign_settings_are_rejected(change):
    config = read_config(load_study("ces_contamination"))
    change(config["campaign"])
    with pytest.raises(ValueError):
        campaign.campaign_settings(config)


def test_concurrent_trainings_must_fit_one_gpu(tmp_path):
    text = campaign.DEFAULT_SLURM.read_text().replace("trainings_per_gpu = 2", "trainings_per_gpu = 3")
    (tmp_path / "slurm.toml").write_text(text)
    with pytest.raises(ValueError, match="one GPU"):
        campaign.slurm_settings(tmp_path / "slurm.toml")


def test_prepare_trains_shared_baselines_once_and_packs_workers(prepared):
    _, root, record = prepared
    trainings = record["trainings"]
    assert len(trainings) == 10 * (2 + 8 + 8)
    first = [(t["objective"], t["policy_id"], t["output_dir"]) for t in trainings if t["seed"] == 101]
    assert first[:3] == [
        ("sibson", "nominal", "checkpoints/101/nominal"),
        ("sibson", "robust_0p9", "checkpoints/101/sibson_alpha_0p9"),
        ("sibson", "robust_0p8", "checkpoints/101/sibson_alpha_0p8"),
    ]
    assert ("sibson", "oracle", "checkpoints/101/oracle") in first
    assert all(t["policy_id"].startswith("robust_") for t in trainings if t["objective"] == "arimoto")
    assert sorted(i for worker in record["workers"] for i in worker) == list(range(len(trainings)))
    assert len(record["workers"]) == record["slurm"]["max_gpus"]
    assert (root / "config.toml").read_bytes() == load_study("location_bias").DEFAULT_CONFIG.read_bytes()
    checksums = json.loads((root / "checksums.json").read_text())
    assert {"campaign.json", "config.toml", "source/experiments/campaign.py", "source/robayesed/__init__.py"} <= set(checksums)
    assert "source/experiments/studies/location_bias/study.py" in checksums
    assert not any("ces_contamination" in name or "__pycache__" in name for name in checksums)


def test_stage_scripts_set_the_stage_environment(prepared):
    _, root, _ = prepared
    train, evaluate, report = ((root / "slurm" / f"{s}.sbatch").read_text() for s in ("train", "evaluate", "report"))
    assert "JAX_ENABLE_X64=false" in train and "XLA_PYTHON_CLIENT_MEM_FRACTION=0.45" in train
    assert 'train --worker "$SLURM_ARRAY_TASK_ID"' in train
    assert "JAX_ENABLE_X64=true" in evaluate and 'evaluate --seed-index "$SLURM_ARRAY_TASK_ID"' in evaluate
    assert "--gres" not in report and "JAX_PLATFORMS=cpu" in report
    assert all(f"cd {root / 'source'}" in script for script in (train, evaluate, report))
    assert all(script.rstrip().endswith('"$@"') for script in (train, evaluate, report))


def test_evaluations_order_policies_and_share_baselines(prepared):
    study, root, record = prepared
    tasks = list(campaign.evaluation_tasks(study, root, record, [103]))
    assert len(tasks) == 10 * 2
    task = next(t for t in tasks if t["objective"] == "arimoto" and t["bank"] == 10009)
    assert task["output_dir"] == root / "evaluations/arimoto/seed_103/bank_10009"
    assert task["config"]["experiment"]["objective"] == "arimoto" and task["config"]["experiment"]["seed"] == 103
    assert {k: str(v.relative_to(root)) for k, v in task["checkpoints"].items()} == {
        "nominal": "checkpoints/103/nominal",
        **{f"robust_0p{i}": f"checkpoints/103/arimoto_alpha_0p{i}" for i in range(9, 1, -1)},
        "oracle": "checkpoints/103/oracle",
    }
    assert list(task["checkpoints"])[1:3] == ["robust_0p9", "robust_0p8"]


def test_control_evaluations_deploy_the_assumed_model_without_the_oracle(prepared):
    study, root, record = prepared
    tasks = list(campaign.evaluation_tasks(study, root, record, [103], control=True))
    assert len(tasks) == 10 * 2
    task = next(t for t in tasks if t["objective"] == "arimoto" and t["bank"] == 10009)
    assert task["output_dir"] == root / "evaluations/control/arimoto/seed_103/bank_10009"
    assert task["config"]["truth"] == task["config"]["model"]
    assert list(task["checkpoints"]) == ["nominal", *(f"robust_0p{i}" for i in range(9, 1, -1))]


def test_changed_or_moved_campaigns_are_rejected(prepared, tmp_path):
    _, root, _ = prepared
    copied = tmp_path / "copy"
    shutil.copytree(root, copied)
    with pytest.raises(ValueError, match="moved"):
        campaign.load_campaign(copied)
    path = copied / "source/experiments/report.py"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        campaign.load_campaign(copied)


def test_partial_outputs_need_inspection(tmp_path):
    assert not campaign._complete(tmp_path / "missing")
    (tmp_path / "partial").mkdir()
    with pytest.raises(RuntimeError, match="inspection"):
        campaign._complete(tmp_path / "partial")


def test_submit_chains_stages_and_refuses_a_second_submission(prepared, tmp_path, monkeypatch):
    _, root, record = prepared
    planned = campaign.submit(root, record, dry_run=True)
    assert not (root / "submission.json").exists()
    assert "--array=0-5%6" in planned["commands"]["train"]
    assert "--dependency=afterok:TRAIN_JOB" in planned["commands"]["evaluate"]
    assert "--array=0-9%6" in planned["commands"]["evaluate"]
    assert "--dependency=afterok:EVALUATE_JOB" in planned["commands"]["report"]
    assert f"--output={root / 'logs' / 'report_%j.out'}" in planned["commands"]["report"]
    copied = tmp_path / "copy"
    shutil.copytree(root, copied)
    record = {**copy.deepcopy(record), "root": str(copied)}
    jobs = iter(["11", "12;cluster", "13"])
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda command, text: next(jobs))
    submitted = campaign.submit(copied, record)
    assert submitted["jobs"] == {"train": "11", "evaluate": "12", "report": "13"}
    assert "--dependency=afterok:11" in submitted["commands"]["evaluate"]
    assert "--dependency=afterok:12" in submitted["commands"]["report"]
    assert json.loads((copied / "submission.json").read_text())["status"] == "submitted"
    with pytest.raises(FileExistsError):
        campaign.submit(copied, record)


def test_actions_run_the_frozen_source(prepared, monkeypatch):
    _, root, _ = prepared
    calls = []
    monkeypatch.setattr(campaign.subprocess, "run", lambda command, cwd, check: calls.append((command, cwd)) or _Done())
    campaign.main(["report", "--campaign", str(root)])
    (command, cwd), = calls
    assert cwd == root / "source"
    assert command[:3] == [sys.executable, "-m", "experiments.campaign"] and command[-2:] == ["--campaign", str(root)]


class _Done:
    returncode = 0


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--study", "location_bias"],
        ["evaluate", "--worker", "0"],
        ["train", "--seed-index", "0"],
        ["report", "--dry-run"],
        ["prepare"],
        ["train", "--control"],
        ["report", "--control"],
    ],
)
def test_options_apply_to_their_actions(argv, tmp_path):
    with pytest.raises(SystemExit):
        campaign.main([*argv, "--campaign", str(tmp_path / "campaign")])


def small_campaign(tmp_path):
    """Prepared location campaign with two training seeds, one objective and two banks."""
    study = load_study("location_bias")
    text = study.DEFAULT_CONFIG.read_text()
    text = text.replace("seeds = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]", "seeds = [101, 103]")
    text = text.replace('objectives = ["sibson", "arimoto"]', 'objectives = ["sibson"]')
    text = text.replace("evaluation_seeds = [10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093]", "evaluation_seeds = [11, 12]")
    (tmp_path / "config.toml").write_text(text)
    root = tmp_path / "campaign"
    campaign.prepare(study, root, tmp_path / "config.toml", campaign.DEFAULT_SLURM)
    return study, root, campaign.load_campaign(root)


def test_control_evaluations_run_with_the_control_flag(tmp_path, monkeypatch):
    study, root, record = small_campaign(tmp_path)
    calls = []
    monkeypatch.setattr(campaign, "_run", lambda root, stage, command, log: calls.append((command, log)) or 0)
    campaign.evaluate(study, root, record, seed_index=0, control=True)
    assert [log for _, log in calls] == [f"evaluate_control_sibson_seed_101_bank_{bank}.out" for bank in (11, 12)]
    assert all("--control" in command for command, _ in calls)
    command = calls[0][0]
    assert command[command.index("--output-dir") + 1] == str(root / "evaluations/control/sibson/seed_101/bank_11")


def test_control_submission_needs_every_training_complete(tmp_path, monkeypatch):
    _, root, record = small_campaign(tmp_path)
    with pytest.raises(ValueError, match="training complete"):
        campaign.submit(root, record, control=True, dry_run=True)
    for task in record["trainings"]:
        (root / task["output_dir"]).mkdir(parents=True)
        mark_complete(root / task["output_dir"], required=())
    planned = campaign.submit(root, record, control=True, dry_run=True)
    (command,) = planned["commands"].values()
    assert command[-2:] == [str(root / "slurm" / "evaluate.sbatch"), "--control"]
    assert "--array=0-1%6" in command and not any(part.startswith("--dependency") for part in command)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda command, text: "21")
    assert campaign.submit(root, record, control=True)["jobs"] == {"evaluate": "21"}
    assert (root / "control_submission.json").exists() and not (root / "submission.json").exists()
    with pytest.raises(FileExistsError):
        campaign.submit(root, record, control=True)


def test_completed_evaluations_are_verified_and_skipped(tmp_path, monkeypatch):
    study, root, record = small_campaign(tmp_path)
    tasks = list(campaign.evaluation_tasks(study, root, record, [101]))
    for policy_id, path in tasks[0]["checkpoints"].items():
        path.mkdir(parents=True)
        (path / "policy.pkl").write_bytes(policy_id.encode())
    records = {}
    for task in tasks:
        records[task["bank"]] = meta = {
            "config": task["config"],
            "evaluation_seed": task["bank"],
            "split": record["split"],
            "policies": [{"policy_id": policy_id} for policy_id in task["checkpoints"]],
            "checkpoints": {
                p: {"policy_sha256": campaign.file_hash(path / "policy.pkl")} for p, path in task["checkpoints"].items()
            },
        }
        task["output_dir"].mkdir(parents=True)
        write_json(task["output_dir"] / "metadata.json", meta)
        mark_complete(task["output_dir"], required=("metadata.json",))
    monkeypatch.setattr(campaign, "_run", lambda *args: pytest.fail("a completed evaluation was rerun"))
    campaign.evaluate(study, root, record, seed_index=0)
    records[12]["policies"].reverse()
    write_json(tasks[1]["output_dir"] / "metadata.json", records[12])
    mark_complete(tasks[1]["output_dir"], required=("metadata.json",))
    with pytest.raises(ValueError, match="differs from the campaign"):
        campaign.evaluate(study, root, record, seed_index=0)
