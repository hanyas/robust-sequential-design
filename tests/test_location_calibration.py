"""Location bias, training recipe, and paired multi-bank reporting checks."""

import copy
import json
from dataclasses import asdict

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.plan import main as plan
from experiments.studies.location_calibration_bias import evaluate
from experiments.studies.location_calibration_bias import report
from experiments.studies.location_calibration_bias.study import DEFAULT_CONFIG
from experiments.studies.location_calibration_bias.study import configured_policy_specs
from experiments.studies.location_calibration_bias.study import create_model
from experiments.studies.location_calibration_bias.study import entropy_settings
from experiments.studies.location_calibration_bias.study import load_policy
from experiments.studies.location_calibration_bias.study import model_settings
from experiments.studies.location_calibration_bias.study import override_bias
from experiments.studies.location_calibration_bias.study import objectives_compatible
from experiments.studies.location_calibration_bias.study import read_config
from experiments.studies.location_calibration_bias.train import training_kwargs


def recipe():
    config = read_config(DEFAULT_CONFIG)
    config["experiment"]["robust_alphas"] = [0.4]
    config["training"]["num_time_steps"] = 2
    config["evaluation"].update(num_trajectories=4, num_spce_samples=8, bootstrap_draws=64)
    return config


def test_training_uses_the_learned_entropy_recipe():
    config = read_config(DEFAULT_CONFIG)
    kwargs = training_kwargs(config)
    assert kwargs["num_learning_epochs"] == 5000
    assert kwargs["entropy_init_mult"] == 0.2
    assert kwargs["entropy_learning_rate"] == 1e-4
    assert kwargs["entropy_decay_rate"] == 0.0007
    assert "entropy_schedule" not in kwargs
    assert -2 - 5000 * kwargs["entropy_decay_rate"] == pytest.approx(-5.5)


def test_planner_uses_new_campaign_directory(capsys):
    result = plan(["--study", "location_calibration_bias", "--campaign", "test_plan_only"])
    # Ten training seeds, each with the nominal, four robust and the oracle policy.
    assert len(result["tasks"]) == 10 * 6
    assert all("/location_calibration_bias/campaigns/test_plan_only/" in task["output_dir"] for task in result["tasks"])


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "learned", "learning_rate": 0},
        {"mode": "learned", "decay_rate": -0.1},
        {"mode": "learned", "init_value": float("nan")},
        {"mode": "learned", "hold_epochs": 10},
        {"mode": "learned", "schedule": "cosine"},
        {"mode": "cosine", "init_value": 0.1},
        {"mode": "constant", "init_value": 0.1},
    ],
)
def test_invalid_entropy_settings_fail_before_training(settings):
    with pytest.raises(ValueError):
        entropy_settings({"entropy": settings})


def test_inactive_legacy_likelihood_settings_are_dropped():
    recorded = {"contamination_prob": 0.0, "outlier_scale": 2.0, **read_config(DEFAULT_CONFIG)["model"]}
    assert model_settings(recorded) == model_settings(read_config(DEFAULT_CONFIG)["model"])
    assert "contamination_prob" not in model_settings(recorded)
    for name, value in (("contamination_prob", 0.1), ("radial_noise_scale", 0.5), ("source_amplitudes", [1.0, 2.0])):
        with pytest.raises(ValueError, match="not supported"):
            model_settings({name: value})


@pytest.mark.parametrize("bias", [-3.0, -0.75, 0.0, 1.5])
def test_bias_changes_only_observation_mean_and_oracle_training_model(bias):
    config = recipe()
    changed = override_bias(config, bias)
    assert config["truth"]["observation_bias"] == -2
    specs = configured_policy_specs(changed)
    assert all(spec.train_model.get("observation_bias", 0) == 0 for spec in specs if spec.role != "oracle")
    assert specs[-1].train_model.get("observation_bias", 0) == bias
    theta, obs, design = jnp.asarray([0.2, -0.1, 1.2, 0.3]), jnp.zeros(1), jnp.asarray([0.1, 0.2])
    base = create_model(config["model"]).likelihood._dist(theta, obs, design)
    true = create_model(changed["truth"]).likelihood._dist(theta, obs, design)
    np.testing.assert_allclose(true.mean() - base.mean(), bias, atol=1e-6)
    np.testing.assert_allclose(true.stddev(), base.stddev())


def make_cohort(root, bias, seed, bank, *, edit=None, omit_policies=()):
    config = override_bias(recipe(), bias)
    config["experiment"]["seed"] = seed
    specs = [s for s in configured_policy_specs(config)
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


def test_loader_rejects_objective_change_before_loading_weights(tmp_path):
    config = recipe()
    spec = configured_policy_specs(config)[1]
    meta = {"config": copy.deepcopy(config)}
    meta["config"]["experiment"]["objective"] = "arimoto"
    write_json(tmp_path / "results.json", meta)
    (tmp_path / "_SUCCESS").write_text("complete\n")
    with pytest.raises(ValueError, match="objective mismatch"):
        load_policy(config, spec, tmp_path)


def test_shared_alpha_one_baselines_are_accepted_for_both_objectives(tmp_path):
    assert objectives_compatible("sibson", "arimoto", 1.0)
    assert objectives_compatible("arimoto", "sibson", 1.0)
    assert not objectives_compatible("sibson", "arimoto", 0.8)
    assert not objectives_compatible("unknown", "arimoto", 1.0)

    def edit(meta):
        meta["config"]["experiment"]["objective"] = "arimoto"
        meta["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"]["objective"] = "arimoto"

    directory = make_cohort(tmp_path, -1.5, 1, 11, edit=edit)
    result = report.aggregate([directory], expected_seeds=[1], expected_banks=[11], draws=16, require_oracle=True)
    assert result["configuration"]["objective"] == "arimoto"
    assert {row["policy_id"] for row in result["rows"]} == {"nominal", "robust_0p4", "oracle"}


def test_evaluation_cli_bias_is_applied_without_changing_assumptions(monkeypatch, tmp_path):
    seen = {}

    def capture(config, *args, **kwargs):
        seen.update(config=config, options=kwargs)

    monkeypatch.setattr(evaluate, "evaluate", capture)
    evaluate.main(
        [
            "--checkpoint-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--bias",
            "1.25",
            "--policy-id",
            "nominal",
            "--policy-id",
            "robust_0p4",
        ]
    )
    assert seen["config"]["truth"]["observation_bias"] == 1.25
    assert seen["config"]["model"].get("observation_bias", 0) == 0
    with pytest.raises(SystemExit):
        evaluate.main(
            ["--checkpoint-root", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--bias", "1.25", "--control"]
        )
