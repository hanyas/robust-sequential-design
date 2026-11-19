"""Paired multi-bank reporting checks for the location study."""

import copy
import json
from dataclasses import asdict

import numpy as np
import pytest

from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import load_study
from experiments.shared.study import read_config
from experiments.studies.location_bias import report

STUDY = load_study("location_bias")


def recipe():
    config = read_config(STUDY)
    config["experiment"]["robust_alphas"] = [0.4]
    config["training"]["num_time_steps"] = 2
    config["evaluation"].update(num_trajectories=4, num_spce_samples=8)
    return config


def with_bias(config, bias):
    config = copy.deepcopy(config)
    config["truth"]["observation_bias"] = float(bias)
    return config


def make_cohort(root, bias, seed, bank, *, edit=None, omit_policies=()):
    config = with_bias(recipe(), bias)
    config["experiment"]["seed"] = seed
    specs = [s for s in configured_policy_specs(STUDY, config)
             if (bias != 0 or s.role != "oracle") and s.policy_id not in omit_policies]
    metadata = {
        "status": "complete",
        "config": config,
        "dgp": config["truth"],
        "spce_likelihood": config["truth"],
        "spce_contrast_prior": config["truth"],
        "split": "fresh",
        "policy_actions": "deterministic mean",
        "evaluation_seed": bank,
        "policies": [asdict(s) for s in specs],
        "checkpoints": {},
    }
    for spec in specs:
        metadata["checkpoints"][spec.policy_id] = {
            "policy_sha256": f"actor-{seed}-{spec.policy_id}-{bias if spec.role == 'oracle' else 0}",
            "training": {
                **asdict(spec),
                "training_seed": seed,
                "training_dgp": spec.train_model,
                "checkpoint_kind": "final",
                "epoch": 5000,
                "config": copy.deepcopy(config),
            },
        }
    if edit:
        edit(metadata)
    rng = np.random.default_rng(bank)
    base = np.linspace(0.1, 0.4, 4) + seed / 100 + bank / 1000
    offsets = {"nominal": 0, "robust_0p4": -0.1 if bias == 0 else 0.5, "oracle": 0.25}
    p = len(specs)
    arrays = dict(
        policy_id=np.asarray([s.policy_id for s in specs]),
        spce_utilities=np.asarray([base + offsets[s.policy_id] for s in specs]),
        true_parameters=rng.normal(size=(4, 4)),
        contrast_parameters=rng.normal(size=(7, 4)),
        true_standardized_residuals=np.zeros((p, 4, 2)),
        observations=np.zeros((p, 4, 3, 1)),
        designs=np.zeros((p, 4, 2, 2)),
        metadata_json=np.array(json.dumps(metadata)),
    )
    directory = root / f"bias_{bias}_seed_{seed}_bank_{bank}"
    directory.mkdir(parents=True)
    write_json(directory / "metadata.json", metadata)
    np.savez_compressed(directory / "metrics.npz", **arrays)
    mark_complete(directory, required=("metadata.json", "metrics.npz"))
    return directory


def test_bias_sweep_crossed_report_retains_controls_pairing_and_negative_regret(tmp_path):
    dirs = [make_cohort(tmp_path, b, s, e) for b in (-1.5, 0, 0.75) for s in (1, 2) for e in (11, 12)]
    result = report.aggregate(dirs, expected_seeds=[1, 2], expected_banks=[11, 12], draws=64, require_oracle=True)
    assert result["biases"] == [-1.5, 0, 0.75]
    for row in result["rows"]:
        if row["policy_id"] != "robust_0p4":
            continue
        assert "crossed" in row["interval_scope"]
        if row["bias"] == 0:
            assert row["gain_nats"] == pytest.approx(-0.1)
            assert row["regret_nats"] is None
        else:
            assert row["gain_nats"] == pytest.approx(0.5)
            np.testing.assert_allclose(row["gain_interval_95"], [0.5, 0.5])
            assert row["regret_nats"] == pytest.approx(-0.25)
            assert row["gain_increase_over_control_nats"] == pytest.approx(0.6)
    report.write_report(result, tmp_path / "report")
    verify_checksums(tmp_path / "report")
    assert (tmp_path / "report/summary.csv").is_file()
    with pytest.raises(FileExistsError):
        report.write_report(result, tmp_path / "report")


def test_report_requires_all_requested_cells_and_can_select_one_bias(tmp_path):
    dirs = [make_cohort(tmp_path, b, 1, 11) for b in (-1.5, 0)]
    with pytest.raises(ValueError, match="incomplete or extra"):
        report.aggregate(dirs, expected_seeds=[1, 2], expected_banks=[11], draws=16)
    selected = report.aggregate(dirs, expected_seeds=[1], expected_banks=[11], biases=[-1.5], draws=16)
    assert selected["biases"] == [-1.5]
    assert all("trajectories" in row["interval_scope"] for row in selected["rows"])
    with pytest.raises(ValueError, match="requested bias"):
        report.aggregate(dirs, expected_seeds=[1], expected_banks=[11], biases=[-1.5, 2], draws=16)


def test_report_explicit_policy_selection_preserves_matched_statistics(tmp_path):
    dirs = [make_cohort(tmp_path, b, s, e) for b in (-1.5, 0) for s in (1, 2) for e in (11, 12)]
    options = dict(expected_seeds=[1, 2], expected_banks=[11, 12], draws=32, require_oracle=True)
    full = report.aggregate(dirs, **options)
    selected = report.aggregate(dirs, policy_ids=['nominal', 'oracle'], **options)
    assert selected['rows'] == [row for row in full['rows'] if row['policy_id'] != 'robust_0p4']
    assert selected['cells'] == [row for row in full['cells'] if row['policy_id'] != 'robust_0p4']
    assert selected['training_seeds'] == [1, 2]
    with pytest.raises(ValueError, match='requested policies missing'):
        report.aggregate(dirs, policy_ids=['nominal', 'robust_0p1', 'oracle'], **options)
    with pytest.raises(ValueError, match='requires nominal'):
        report.aggregate(dirs, policy_ids=['robust_0p4', 'oracle'], **options)


def test_report_can_use_different_seed_sets_for_different_policies(tmp_path):
    dirs = [make_cohort(tmp_path, b, s, e, omit_policies=('robust_0p4',) if s == 2 else ())
            for b in (-1.5, 0) for s in (1, 2) for e in (11, 12)]
    common = dict(expected_banks=[11, 12], draws=32, require_oracle=True)
    with pytest.raises(ValueError, match='policy sets differ'):
        report.aggregate(dirs, expected_seeds=[1, 2], **common)
    baseline = report.aggregate(dirs, expected_seeds=[1, 2], policy_ids=['nominal', 'oracle'], **common)
    subset = [p for p in dirs if '_seed_1_' in p.name]
    robust = report.aggregate(subset, expected_seeds=[1],
                              policy_ids=['nominal', 'robust_0p4', 'oracle'], **common)
    assert baseline['training_seeds'] == [1, 2]
    assert robust['training_seeds'] == [1]
    row = next(r for r in robust['rows'] if r['bias'] == -1.5 and r['policy_id'] == 'robust_0p4')
    assert row['per_seed_gains'] == pytest.approx([0.5])
    assert row['regret_nats'] == pytest.approx(-0.25)


def test_historical_float32_scores_are_aggregated_in_float64(tmp_path):
    directory = make_cohort(tmp_path, -1.5, 1, 11)
    with np.load(directory / "metrics.npz", allow_pickle=False) as saved:
        arrays = dict(saved)
    scores = arrays["spce_utilities"].astype(np.float32)
    arrays["spce_utilities"] = scores
    np.savez_compressed(directory / "metrics.npz", **arrays)
    mark_complete(directory, required=("metadata.json", "metrics.npz"))
    result = report.aggregate([directory], expected_seeds=[1], expected_banks=[11], draws=16)
    row = next(r for r in result["rows"] if r["policy_id"] == "robust_0p4")
    assert row["spce_mean"] == scores[1].astype(np.float64).mean()
    assert row["gain_nats"] == (scores[1].astype(np.float64) - scores[0].astype(np.float64)).mean()


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda m: m["checkpoints"]["oracle"]["training"]["train_model"].update(observation_bias=-2), "training model"),
        (lambda m: m["checkpoints"]["nominal"]["training"].update(epoch=2000), "full-budget"),
        (
            lambda m: m["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"].update(objective="arimoto"),
            "recipe",
        ),
    ],
)
def test_report_rejects_wrong_oracle_budget_or_objective(tmp_path, mutation, message):
    directory = make_cohort(tmp_path, -1.5, 1, 11, edit=mutation)
    with pytest.raises(ValueError, match=message):
        report.aggregate([directory], expected_seeds=[1], expected_banks=[11], draws=16)


def test_shared_alpha_one_baselines_are_accepted_for_both_objectives(tmp_path):
    def edit(meta):
        meta["config"]["experiment"]["objective"] = "arimoto"
        meta["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"]["objective"] = "arimoto"

    directory = make_cohort(tmp_path, -1.5, 1, 11, edit=edit)
    result = report.aggregate([directory], expected_seeds=[1], expected_banks=[11], draws=16, require_oracle=True)
    assert result["configuration"]["objective"] == "arimoto"
    assert {row["policy_id"] for row in result["rows"]} == {"nominal", "robust_0p4", "oracle"}
