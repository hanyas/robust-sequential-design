"""CES campaign pairing, checkpoint compatibility and compact scheduling checks."""

import copy
import json
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.studies.ces_contamination import campaign
from experiments.studies.ces_contamination import report
from experiments.studies.ces_contamination.study import DEFAULT_CONFIG
from experiments.studies.ces_contamination.study import configured_policy_specs
from experiments.studies.ces_contamination.study import entropy_settings
from experiments.studies.ces_contamination.study import model_settings
from experiments.studies.ces_contamination.study import objectives_compatible
from experiments.studies.ces_contamination.study import read_config
from experiments.studies.ces_contamination.train import training_kwargs
from experiments.studies.location_calibration_bias.study import (
    entropy_settings as location_entropy,
)


def recipe():
    config = read_config(DEFAULT_CONFIG)
    config["experiment"]["robust_alphas"] = [0.4]
    config["training"]["num_time_steps"] = 2
    config["evaluation"].update(num_trajectories=4, num_spce_samples=8)
    return config


def cohort(root, condition, seed, bank, edit=None, omit=(), alphas=None):
    config = recipe()
    if alphas is not None:
        config["experiment"]["robust_alphas"] = alphas
    config["experiment"]["seed"] = seed
    if condition == "control":
        config["truth"] = copy.deepcopy(config["model"])
    specs = [
        s
        for s in configured_policy_specs(config)
        if not (condition == "control" and s.role == "oracle") and s.policy_id not in omit
    ]
    meta = dict(
        status="complete",
        config=config,
        dgp=config["truth"],
        spce_likelihood=config["truth"],
        spce_contrast_prior=config["truth"],
        split="fresh",
        policy_actions="deterministic mean",
        evaluation_seed=bank,
        rollout_key=[bank, 0],
        policies=[asdict(s) for s in specs],
        checkpoints={},
    )
    for spec in specs:
        meta["checkpoints"][spec.policy_id] = dict(
            policy_sha256=f"{seed}-{spec.policy_id}",
            training=dict(
                **asdict(spec),
                training_seed=seed,
                training_dgp=spec.train_model,
                checkpoint_kind="final",
                epoch=5000,
                config=copy.deepcopy(config),
            ),
        )
    if edit:
        edit(meta)
    rng = np.random.default_rng(bank)
    offsets = dict(nominal=0, robust_0p4=0.5 if condition == "binary" else -0.1, robust_0p1=0.7, oracle=0.25)
    arrays = dict(
        policy_id=np.asarray([s.policy_id for s in specs]),
        spce_utilities=np.asarray([np.arange(4) / 10 + seed / 100 + bank / 1000 + offsets[s.policy_id] for s in specs]),
        true_parameters=rng.normal(size=(4, 5)),
        contrast_parameters=rng.normal(size=(7, 5)),
        observations=np.zeros((len(specs), 4, 3, 1)),
        designs=np.zeros((len(specs), 4, 2, 6)),
        metadata_json=np.array(json.dumps(meta)),
    )
    out = root / f"{condition}_{seed}_{bank}"
    out.mkdir(parents=True)
    write_json(out / "metadata.json", meta)
    np.savez_compressed(out / "metrics.npz", **arrays)
    mark_complete(out, required=("metadata.json", "metrics.npz"))
    return out


def test_training_recipe_preserved_except_entropy():
    archive = Path(
        "experiments/artifacts/ces_contamination/archive/discovery-20260930/binary-confirmation-alpha06/config.toml"
    )
    if not archive.is_file():
        pytest.skip("historical artifact not installed")
    # The archived discovery run used a cosine entropy schedule, which is no
    # longer supported, so read its TOML directly.
    old, new = tomllib.loads(archive.read_text()), read_config(DEFAULT_CONFIG)
    for section in ("training", "inference", "policy", "critic", "callback", "checkpoint"):
        assert old[section] == new[section], section
    for section in ("model", "truth"):
        assert model_settings(old[section]) == model_settings(new[section]), section
    assert entropy_settings(new) == location_entropy(new)
    kwargs = training_kwargs(new)
    assert kwargs["entropy_init_mult"] == 0.2 and kwargs["entropy_learning_rate"] == 1e-4
    assert kwargs["entropy_decay_rate"] == 0.0007
    assert kwargs["discount"] == 1
    assert new["evaluation"]["num_spce_samples"] == 262144


def test_shared_baselines_but_distinct_robust_objectives(tmp_path):
    assert objectives_compatible("sibson", "arimoto", 1)
    assert not objectives_compatible("sibson", "arimoto", 0.8)
    assert not objectives_compatible("invalid", "arimoto", 1)

    def edit(meta):
        meta["config"]["experiment"]["objective"] = "arimoto"
        meta["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"]["objective"] = "arimoto"

    directory = cohort(tmp_path, "binary", 1, 11, edit)
    result = report.aggregate([directory], expected_seeds=[1], expected_banks=[11], draws=16, require_oracle=True)
    assert result["configuration"]["objective"] == "arimoto"


def test_crossed_pairing_controls_and_recovery(tmp_path):
    dirs = [cohort(tmp_path, c, s, b) for c in ("binary", "control") for s in (1, 2) for b in (11, 12)]
    result = report.aggregate(dirs, expected_seeds=[1, 2], expected_banks=[11, 12], draws=64, require_oracle=True)
    row = next(r for r in result["rows"] if r["condition"] == "binary" and r["policy_id"] == "robust_0p4")
    assert row["gain_nats"] == pytest.approx(0.5)
    assert row["regret_nats"] == pytest.approx(-0.25)
    assert row["oracle_gap_recovery"] == pytest.approx(2)
    assert row["gain_increase_over_control_nats"] == pytest.approx(0.6)
    assert "crossed" in row["interval_scope"]
    np.testing.assert_allclose(row["gain_interval_95"], [0.5, 0.5])
    report.write_report(result, tmp_path / "report")
    verify_checksums(tmp_path / "report")
    with pytest.raises(ValueError, match="incomplete or extra"):
        report.aggregate(dirs[:-1], expected_seeds=[1, 2], expected_banks=[11, 12], draws=16)


@pytest.mark.parametrize("parameter_roundoff", [False,True])
def test_duplicate_baseline_score_rounding_is_recorded_but_changed_scores_fail(tmp_path,parameter_roundoff):
    first=cohort(tmp_path/"original","binary",1,11)
    second=cohort(tmp_path/"extension","binary",1,11)
    with np.load(second/"metrics.npz",allow_pickle=False) as data:
        arrays={name:data[name] for name in data.files}
    if parameter_roundoff:
        arrays["true_parameters"]=np.nextafter(arrays["true_parameters"],np.inf)
        arrays["spce_utilities"]+=3e-11
    else:
        arrays["spce_utilities"]+=2*np.finfo(np.float64).eps
    np.savez_compressed(second/"metrics.npz",**arrays)
    mark_complete(second,required=("metadata.json","metrics.npz"))
    cells,_,inputs=report.collect_evaluations([first,second],conditions=["binary"])
    with np.load(first/"metrics.npz") as data:
        for i,p in enumerate(data["policy_id"]):
            np.testing.assert_array_equal(cells["binary",1,11][p]["scores"],data["spce_utilities"][i])
    assert inputs[1]["duplicate_score_roundoff"]
    arrays["spce_utilities"][0,0]+=1e-8
    np.savez_compressed(second/"metrics.npz",**arrays)
    mark_complete(second,required=("metadata.json","metrics.npz"))
    with pytest.raises(ValueError,match="conflicting duplicate cohort"):
        report.collect_evaluations([first,second],conditions=["binary"])


def test_score_tolerance_requires_verified_parameter_roundoff():
    scores=np.array([1.,3.])
    assert not report._same_saved_scores(scores,scores+3e-11)
    assert report._same_saved_scores(scores,scores+3e-11,parameter_roundoff=np.finfo(float).eps)
    assert not report._same_saved_scores(scores,scores+1e-8,parameter_roundoff=np.finfo(float).eps)


@pytest.mark.parametrize(
    "mutation,message",
    [
        (lambda m: m["checkpoints"]["oracle"]["training"]["train_model"].update(rating_num_levels=5), "training model"),
        (lambda m: m["checkpoints"]["nominal"]["training"].update(epoch=2000), "full-budget"),
        (
            lambda m: m["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"].update(objective="arimoto"),
            "recipe",
        ),
        (lambda m: m.update(spce_likelihood=m["config"]["model"]), "scoring model"),
    ],
)
def test_rejects_mismatched_evaluation(tmp_path, mutation, message):
    out = cohort(tmp_path, "binary", 1, 11, mutation)
    with pytest.raises(ValueError, match=message):
        report.aggregate([out], expected_seeds=[1], expected_banks=[11], draws=16)


def test_missing_policy_and_unpaired_bank_are_rejected(tmp_path):
    a = cohort(tmp_path, "binary", 1, 11)
    b = cohort(tmp_path, "binary", 2, 11, omit=("robust_0p4",))
    with pytest.raises(ValueError, match="policy sets differ"):
        report.aggregate([a, b], expected_seeds=[1, 2], expected_banks=[11], draws=16)
    c = cohort(tmp_path, "binary", 3, 11, lambda m: m.update(rollout_key=[12, 0]))
    with pytest.raises(ValueError, match="rollout keys differ"):
        report.aggregate([a, c], expected_seeds=[1, 3], expected_banks=[11], draws=16)


@pytest.mark.parametrize(
    "field,change,accepted",
    [
        ("true_parameters", "roundoff", True),
        ("true_parameters", "different_sample", False),
        ("true_parameters", "near_zero", False),
        ("true_parameters", "float32", False),
        ("contrast_parameters", "roundoff", False),
    ],
)
def test_shared_bank_roundoff_is_narrow_and_recorded(tmp_path, field, change, accepted):
    a = cohort(tmp_path, "binary", 1, 11)
    b = cohort(tmp_path, "binary", 2, 11)
    with np.load(b / "metrics.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    if change == "roundoff":
        arrays[field] = np.nextafter(arrays[field], np.inf)
    elif change == "different_sample":
        arrays[field][0, 0] += 1e-12
    elif change == "near_zero":
        with np.load(a / "metrics.npz", allow_pickle=False) as data:
            reference = {name: data[name] for name in data.files}
        reference[field][0, 0] = 0.0
        np.savez_compressed(a / "metrics.npz", **reference)
        mark_complete(a, required=("metadata.json", "metrics.npz"))
        arrays[field][0, 0] = 1e-20
    else:
        arrays[field] = arrays[field].astype(np.float32)
    np.savez_compressed(b / "metrics.npz", **arrays)
    mark_complete(b, required=("metadata.json", "metrics.npz"))
    if accepted:
        result = report.aggregate([a, b], expected_seeds=[1, 2], expected_banks=[11], draws=16)
        assert result["inputs"][0]["bank_parameter_roundoff_max_absolute"] == 0
        assert 0 < result["inputs"][1]["bank_parameter_roundoff_max_absolute"] < 1e-15
    else:
        with pytest.raises(ValueError, match="shared bank"):
            report.aggregate([a, b], expected_seeds=[1, 2], expected_banks=[11], draws=16)


def test_prepared_campaign_batches_banks_and_shares_baselines(tmp_path):
    root = tmp_path / "campaign"
    result = campaign.prepare(root, DEFAULT_CONFIG)
    plan, manifest = campaign.read_campaign(root)
    # Ten seeds, each with shared nominal/oracle baselines and four alphas per objective.
    assert result["training_runs"] == 100 and result["evaluation_seed_tasks"] == 10
    assert len({t["output_dir"] for t in manifest["tasks"]}) == 100
    assert sum(t["role"] == "nominal" for t in manifest["tasks"]) == 10
    assert sum(t["role"] == "oracle" for t in manifest["tasks"]) == 10
    workers = json.loads((root / "training_workers.json").read_text())
    assert len(workers) == 6
    assert sorted(i for worker in workers for i in worker) == list(range(100))
    paths = json.loads((root / "evaluation_checkpoints.json").read_text())
    for seed in paths.values():
        for name in ("nominal", "oracle"):
            assert seed["sibson"][name] == seed["arimoto"][name]
    calls = list(campaign.evaluation_commands(root, 101, plan))
    assert plan["conditions"] == ["binary"]
    assert len(calls) == 20
    assert len({call[4] for call in calls}) == 10
    assert all(call[3] == "binary" and "--control" not in call[0] for call in calls)
    assert all(("oracle" in call[5]) == (call[3] == "binary") for call in calls)
    assert not (root / "submission.json").exists()
    (root / "config_sibson.toml").write_text("changed")
    with pytest.raises(ValueError, match="changed after preparation"):
        campaign.read_campaign(root)


def test_submission_serializes_own_gpu_campaigns(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    campaign.prepare(root, DEFAULT_CONFIG)
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        if command[0] == "squeue":
            return "222|gres/gpu:1\n222|gres/gpu:1\n223|gres/gpu:a100:4\n224|gres/gpu:0\n"
        return str(300 + len(calls)) + "\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", fake)
    result = campaign.submit(root)
    assert result["existing_gpu_dependencies"] == ["222", "223"]
    assert len([c for c in calls if c[0] == "sbatch"]) == 3
    assert "--array=0-5%6" in calls[1]
    assert "--dependency=afterany:222:223" in calls[1]
    assert "--array=0-9%6" in calls[2]
    assert "--dependency=afterok:" + result["jobs"]["train"] in calls[2]
    assert "--dependency=afterok:" + result["jobs"]["evaluate"] in calls[3]
    with pytest.raises(FileExistsError):
        campaign.submit(root)


def test_cli_reexec_binds_explicit_campaign_path(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    campaign.prepare(root, DEFAULT_CONFIG)
    seen = []
    monkeypatch.setattr(campaign.subprocess, "run", lambda command, **kwargs: seen.append((command, kwargs)))
    campaign.main(["check", "--campaign", str(root)])
    assert seen[0][0][-2:] == ["--campaign", str(root)]
    assert seen[0][1]["cwd"] == root / "source"


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
def test_five_seed_single_objective_campaign(tmp_path, objective):
    config_path = tmp_path / "selected.toml"
    text = (
        DEFAULT_CONFIG.read_text()
        .replace(
            "seeds = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]",
            "seeds = [101, 103, 107, 109, 113]",
        )
        .replace(
            "robust_alphas = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]", "robust_alphas = [0.8, 0.6, 0.4, 0.2]"
        )
        .replace('objectives = ["sibson", "arimoto"]', f'objectives = ["{objective}"]')
    )
    config_path.write_text(text)
    root = tmp_path / "campaign"
    campaign.prepare(root, config_path)
    plan, manifest = campaign.read_campaign(root)
    assert plan["objectives"] == [objective]
    assert len(manifest["tasks"]) == 30
    assert sum(t["role"] == "oracle" for t in manifest["tasks"]) == 5
    assert sum(t["role"] == "nominal" for t in manifest["tasks"]) == 5
    assert len(list(root.glob("config_*.toml"))) == 1
    calls = list(campaign.evaluation_commands(root, 101, plan))
    assert len(calls) == 10
    assert all(call[3] == "binary" and "oracle" in call[5] and "--control" not in call[0] for call in calls)
    assert {call[2] for call in calls} == {objective}
    assert {call[4] for call in calls} == set(plan["evaluation_seeds"])
    workers = json.loads((root / "training_workers.json").read_text())
    assert sorted(i for group in workers for i in group) == list(range(30))


def test_free_slots_start_while_deferred_workers_wait(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    campaign.prepare(root, DEFAULT_CONFIG)
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        if command[0] == "squeue":
            return "222|gres/gpu:1\n222|gres/gpu:1\n223|gres/gpu:0\n"
        return str(300 + len(calls)) + "\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", fake)
    result = campaign.submit(root)
    assert result["existing_gpu_requests"] == 2
    assert result["immediate_workers"] == 4
    assert "--array=0-3%4" in calls[1]
    assert not any(arg.startswith("--dependency") for arg in calls[1])
    assert "--array=4-5%2" in calls[2]
    assert "--dependency=afterany:222" in calls[2]
    jobs = result["jobs"]
    assert f"--dependency=afterok:{jobs['train']}:{jobs['train_deferred']}" in calls[3]
    assert f"--dependency=afterok:{jobs['evaluate']}" in calls[4]


@pytest.mark.parametrize("conditions", [["binary"], ["binary", "control"]])
def test_single_objective_report_finishes_without_arimoto(tmp_path, monkeypatch, conditions):
    plan = dict(
        objectives=["sibson"],
        conditions=conditions,
        training_seeds=[1, 2],
        evaluation_seeds=[11, 12],
        evaluation=dict(bootstrap_draws=16),
        bootstrap_seed=90871,
    )
    monkeypatch.setattr(campaign, "read_campaign", lambda root: (plan, {}))
    for condition in plan["conditions"]:
        for seed in plan["training_seeds"]:
            for bank in plan["evaluation_seeds"]:
                directory = cohort(tmp_path / "inputs", condition, seed, bank)
                destination = tmp_path / "evaluations" / "sibson" / condition / f"seed_{seed}" / f"bank_{bank}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                directory.rename(destination)
    campaign.report(tmp_path)
    assert (tmp_path / "reports/_SUCCESS").is_file()
    verify_checksums(tmp_path / "reports")
    assert not (tmp_path / "reports/arimoto").exists()
    summary = json.loads((tmp_path / "reports/sibson/summary.json").read_text())
    assert summary["conditions"] == conditions
    if conditions == ["binary"]:
        assert "control" not in (tmp_path / "reports/RESULTS.md").read_text()


def test_explicit_after_job_waits_even_with_free_gpus(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    campaign.prepare(root, DEFAULT_CONFIG)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *args, **kwargs: "222|gres/gpu:1\n223|gres/gpu:1\n")
    preview = campaign.submit(root, dry_run=True, after_jobs=["222"])
    assert preview["immediate_workers"] == 0
    assert set(preview["commands"]) == {"train", "evaluate", "report"}
    assert "--array=0-5%6" in preview["commands"]["train"]
    assert "--dependency=afterok:222,afterany:223" in preview["commands"]["train"]
    assert not (root / "submission.json").exists()


def test_expansion_reuses_baselines_and_trains_only_requested_alphas(tmp_path, monkeypatch):
    sources = []
    for index, seeds in enumerate(([101, 103, 107, 109, 113], [127, 131, 137, 139, 149])):
        cfg = tmp_path / f"previous_{index}.toml"
        cfg.write_text(
            DEFAULT_CONFIG.read_text()
            .replace("seeds = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]", f"seeds = {seeds}")
            .replace('objectives = ["sibson", "arimoto"]', 'objectives = ["sibson"]')
        )
        source = tmp_path / f"previous_{index}"
        campaign.prepare(source, cfg)
        sources.append(source)
    cfg = tmp_path / "expansion.toml"
    cfg.write_text(DEFAULT_CONFIG.read_text() + '\n[campaign.alphas_by_objective]\nsibson = [0.9, 0.7, 0.5, 0.3, 0.1]\narimoto = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]\n')
    root = tmp_path / "expansion"
    result = campaign.prepare(root, cfg, sources)
    plan, manifest = campaign.read_campaign(root)
    assert result["training_runs"] == 140
    assert all(task["role"] == "robust" for task in manifest["tasks"])
    for objective, alphas in plan["alphas_by_objective"].items():
        tasks = [t for t in manifest["tasks"] if read_config(t["config_path"])["experiment"]["objective"] == objective]
        assert len(tasks) == 10 * len(alphas)
        assert {t["alpha"] for t in tasks} == set(alphas)
        assert all(sum(t["seed"] == seed and t["alpha"] == alpha for t in tasks) == 1
                   for seed in plan["training_seeds"] for alpha in alphas)
    baselines = json.loads((root / "reused_baselines.json").read_text())["tasks"]
    assert len(baselines) == 20
    paths = json.loads((root / "evaluation_checkpoints.json").read_text())
    for task in baselines:
        for objective in plan["objectives"]:
            assert paths[str(task["seed"])][objective][task["role"]] == task["output_dir"]
    calls = [c for seed in plan["training_seeds"] for c in campaign.evaluation_commands(root, seed, plan)]
    assert len(calls) == 200
    for command, _, objective, condition, _, selected, _ in calls:
        assert condition == "binary" and "--control" not in command
        assert len(selected) == (7 if objective == "sibson" else 11)
        assert "nominal" in selected and "oracle" in selected
    monkeypatch.setattr(campaign, "require_gpu", lambda: None)
    monkeypatch.setattr(campaign, "completed_checkpoint", lambda task: task["role"] == "robust")
    with pytest.raises(RuntimeError, match="missing trained policy"):
        campaign.evaluate_seed(root, 0)
    Path(baselines[0]["config_path"]).write_text(Path(baselines[0]["config_path"]).read_text() + "\n")
    with pytest.raises(ValueError, match="reused baseline configuration changed"):
        campaign.read_campaign(root)


def test_reused_baselines_must_cover_all_seeds_and_match_training(tmp_path):
    previous_cfg = tmp_path / "previous.toml"
    previous_cfg.write_text(DEFAULT_CONFIG.read_text().replace("num_learning_epochs = 5000", "num_learning_epochs = 4000"))
    source = tmp_path / "previous"
    campaign.prepare(source, previous_cfg)
    with pytest.raises(ValueError, match="training recipe differs"):
        campaign.prepare(tmp_path / "incompatible", DEFAULT_CONFIG, [source])
    assert not (tmp_path / "incompatible").exists()
    previous_cfg.write_text(DEFAULT_CONFIG.read_text().replace("seeds = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]", "seeds = [101]"))
    source = tmp_path / "partial"
    campaign.prepare(source, previous_cfg)
    with pytest.raises(ValueError, match="missing reused baselines"):
        campaign.prepare(tmp_path / "missing", DEFAULT_CONFIG, [source])
    assert not (tmp_path / "missing").exists()


def test_explicit_alpha01_exclusion_keeps_other_policies_and_paired_partial_report(tmp_path, monkeypatch):
    plan = dict(
        objectives=["sibson"], conditions=["binary"], training_seeds=[1, 2], evaluation_seeds=[11, 12],
        alphas=[0.4, 0.1], evaluation=dict(bootstrap_draws=16), bootstrap_seed=90871, split="fresh",
        evaluation_exclusions=[dict(objective="sibson", training_seed=1, policy_id="robust_0p1", reason="Failed training abandoned by user")],
    )
    paths, tasks = {}, []
    for seed in plan["training_seeds"]:
        paths[str(seed)] = {"sibson": {name: str(tmp_path / "policies" / str(seed) / name)
                                       for name in ("nominal", "robust_0p4", "robust_0p1", "oracle")}}
        for name, path in paths[str(seed)]["sibson"].items():
            tasks.append(dict(seed=seed, output_dir=path, policy_id=name))
        for bank in plan["evaluation_seeds"]:
            directory = cohort(tmp_path / "inputs", "binary", seed, bank,
                               omit=("robust_0p1",) if seed == 1 else (), alphas=[0.4, 0.1])
            destination = tmp_path / "evaluations/sibson/binary" / f"seed_{seed}" / f"bank_{bank}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            directory.rename(destination)
    write_json(tmp_path / "evaluation_checkpoints.json", paths)
    monkeypatch.setattr(campaign, "read_campaign", lambda root: (plan, dict(tasks=tasks)))
    selected = list(campaign.evaluation_commands(tmp_path, 1, plan))[0][5]
    assert set(selected) == {"nominal", "robust_0p4", "oracle"}
    assert "robust_0p1" in list(campaign.evaluation_commands(tmp_path, 2, plan))[0][5]
    monkeypatch.setattr(campaign, "require_gpu", lambda: None)
    visited = []
    def checkpoint(task):
        visited.append(task["policy_id"])
        return task["policy_id"] == "nominal"
    monkeypatch.setattr(campaign, "completed_checkpoint", checkpoint)
    with pytest.raises(RuntimeError, match="missing trained policy"):
        campaign.evaluate_seed(tmp_path, 0)
    assert visited == ["nominal", "robust_0p4"]
    campaign.report(tmp_path)
    main = json.loads((tmp_path / "reports/sibson/summary.json").read_text())
    partial = json.loads((tmp_path / "reports/sibson/partial/robust_0p1/summary.json").read_text())
    assert main["training_seeds"] == [1, 2]
    assert {r["policy_id"] for r in main["rows"]} == {"nominal", "robust_0p4", "oracle"}
    assert partial["training_seeds"] == [2]
    row = next(r for r in partial["rows"] if r["policy_id"] == "robust_0p1")
    assert row["gain_nats"] == pytest.approx(0.7)
    assert row["regret_nats"] == pytest.approx(-0.45)
    assert "conditional" in partial["uncertainty_note"]
    verify_checksums(tmp_path / "reports")
