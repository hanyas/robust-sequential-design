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
from experiments.studies.ces_contamination import report
from experiments.studies.ces_contamination.study import DEFAULT_CONFIG
from experiments.studies.ces_contamination.study import configured_policy_specs
from experiments.studies.ces_contamination.study import entropy_settings
from experiments.studies.ces_contamination.study import model_settings
from experiments.studies.ces_contamination.study import objectives_compatible
from experiments.studies.ces_contamination.study import read_config
from experiments.studies.ces_contamination.train import training_kwargs
from experiments.studies.location_bias.study import (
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
