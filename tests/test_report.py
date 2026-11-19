"""Pairing, duplicate and aggregation checks of the matched-evaluation report for both paper studies."""

import copy
import json
from dataclasses import asdict

import numpy as np
import pytest

from experiments import report
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.study import STUDIES
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import load_study
from experiments.shared.study import read_config

# Parameter and design dimensions; location bundles also save true-model residuals.
SHAPES = {"location_bias": (4, 2, True), "ces_contamination": (5, 6, False)}
OFFSETS = {"nominal": 0.0, "robust_0p4": 0.5, "oracle": 0.25}


@pytest.fixture(params=STUDIES)
def study(request):
    return load_study(request.param)


def cohort(study, root, seed, bank, *, configure=None, edit=None, omit=()):
    config = read_config(study, seed=seed)
    config["experiment"]["robust_alphas"] = [0.4]
    config["training"]["num_time_steps"] = 2
    config["evaluation"].update(num_trajectories=4, num_spce_samples=8)
    if configure:
        configure(config)
    specs = [spec for spec in configured_policy_specs(study, config) if spec.policy_id not in omit]
    meta = {
        "status": "complete",
        "config": config,
        "dgp": config["truth"],
        "spce_likelihood": config["truth"],
        "spce_contrast_prior": config["truth"],
        "split": "fresh",
        "numerics": {"enable_x64": True, "matmul_precision": "highest"},
        "policy_actions": "deterministic mean",
        "evaluation_seed": bank,
        "rollout_key": [0, bank],
        "policies": [asdict(spec) for spec in specs],
        "checkpoints": {
            spec.policy_id: {
                "policy_sha256": f"{seed}-{spec.policy_id}",
                "training": {
                    **asdict(spec),
                    "training_seed": seed,
                    "training_dgp": spec.train_model,
                    "checkpoint_kind": "final",
                    "epoch": config["training"]["num_learning_epochs"],
                    "config": copy.deepcopy(config),
                },
            }
            for spec in specs
        },
    }
    if edit:
        edit(meta)
    dim, design_dim, residuals = SHAPES[study.__name__.split(".")[-2]]
    rng = np.random.default_rng(bank)
    p = len(specs)
    arrays = {
        "policy_id": np.asarray([spec.policy_id for spec in specs]),
        "spce_utilities": np.asarray([np.arange(4) / 10 + seed / 100 + bank / 1000 + OFFSETS[s.policy_id] for s in specs]),
        "true_parameters": rng.normal(size=(4, dim)),
        "contrast_parameters": rng.normal(size=(7, dim)),
        "observations": np.zeros((p, 4, 3, 1)),
        "designs": np.zeros((p, 4, 2, design_dim)),
        "metadata_json": np.array(json.dumps(meta)),
    }
    if residuals:
        arrays["true_standardized_residuals"] = np.broadcast_to(rng.normal(size=(4, 2)), (p, 4, 2))
    directory = root / f"seed_{seed}_bank_{bank}"
    directory.mkdir(parents=True)
    write_json(directory / "metadata.json", meta)
    np.savez_compressed(directory / "metrics.npz", **arrays)
    mark_complete(directory, required=("metadata.json", "metrics.npz"))
    return directory


def rewrite_arrays(directory, change):
    with np.load(directory / "metrics.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    change(arrays)
    np.savez_compressed(directory / "metrics.npz", **arrays)
    mark_complete(directory, required=("metadata.json", "metrics.npz"))


def test_crossed_report_pairs_policies_and_retains_negative_regret(study, tmp_path):
    dirs = [cohort(study, tmp_path, s, b) for s in (1, 2) for b in (11, 12)]
    result = report.aggregate(study, dirs, expected_seeds=[1, 2], expected_banks=[11, 12], draws=64, require_oracle=True)
    condition = study.deployment_condition(read_config(study)["model"], read_config(study)["truth"])
    assert result[study.CONDITION_KEY] == condition
    assert [row["policy_id"] for row in result["rows"]] == ["nominal", "robust_0p4", "oracle"]
    row = result["rows"][1]
    assert row[study.CONDITION_KEY] == condition and "crossed" in row["interval_scope"]
    assert row["gain_nats"] == pytest.approx(0.5)
    np.testing.assert_allclose(row["gain_interval_95"], [0.5, 0.5])
    assert row["regret_nats"] == pytest.approx(-0.25)
    assert len(result["cells"]) == 12
    report.write_report(study, result, tmp_path / "report")
    verify_checksums(tmp_path / "report")
    assert (tmp_path / "report/summary.csv").is_file()
    with pytest.raises(FileExistsError):
        report.write_report(study, result, tmp_path / "report")
    with pytest.raises(ValueError, match="incomplete or extra"):
        report.aggregate(study, dirs[:-1], expected_seeds=[1, 2], expected_banks=[11, 12], draws=16)


def test_one_cell_report_has_trajectory_intervals(study, tmp_path):
    result = report.aggregate(study, [cohort(study, tmp_path, 1, 11)], expected_seeds=[1], expected_banks=[11], draws=16)
    assert all("trajectories" in row["interval_scope"] for row in result["rows"])


def test_policy_selection_preserves_matched_statistics(study, tmp_path):
    dirs = [cohort(study, tmp_path, s, b) for s in (1, 2) for b in (11, 12)]
    options = dict(expected_seeds=[1, 2], expected_banks=[11, 12], draws=32, require_oracle=True)
    full = report.aggregate(study, dirs, **options)
    selected = report.aggregate(study, dirs, policy_ids=["nominal", "oracle"], **options)
    assert selected["rows"] == [row for row in full["rows"] if row["policy_id"] != "robust_0p4"]
    assert selected["cells"] == [row for row in full["cells"] if row["policy_id"] != "robust_0p4"]
    with pytest.raises(ValueError, match="requested policies missing"):
        report.aggregate(study, dirs, policy_ids=["nominal", "robust_0p1", "oracle"], **options)
    with pytest.raises(ValueError, match="requires nominal"):
        report.aggregate(study, dirs, policy_ids=["robust_0p4", "oracle"], **options)


def test_policy_sets_must_agree_unless_selected(study, tmp_path):
    dirs = [cohort(study, tmp_path, s, b, omit=("robust_0p4",) if s == 2 else ()) for s in (1, 2) for b in (11, 12)]
    options = dict(expected_banks=[11, 12], draws=32, require_oracle=True)
    with pytest.raises(ValueError, match="policy sets differ"):
        report.aggregate(study, dirs, expected_seeds=[1, 2], **options)
    baseline = report.aggregate(study, dirs, expected_seeds=[1, 2], policy_ids=["nominal", "oracle"], **options)
    robust = report.aggregate(study, dirs[:2], expected_seeds=[1], **options)
    assert baseline["training_seeds"] == [1, 2] and robust["training_seeds"] == [1]
    assert robust["rows"][1]["per_seed_gains"] == pytest.approx([0.5])


def test_shared_alpha_one_baselines_serve_both_objectives(study, tmp_path):
    def edit(meta):
        meta["config"]["experiment"]["objective"] = "arimoto"
        meta["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"]["objective"] = "arimoto"

    directory = cohort(study, tmp_path, 1, 11, edit=edit)
    result = report.aggregate(study, [directory], expected_seeds=[1], expected_banks=[11], draws=16, require_oracle=True)
    assert result["configuration"]["objective"] == "arimoto"


@pytest.mark.parametrize(
    "mutation,message",
    [
        (lambda m: m["checkpoints"]["oracle"]["training"].update(train_model=m["config"]["model"]), "train_model"),
        (lambda m: m["checkpoints"]["nominal"]["training"].update(epoch=2000), "full-budget"),
        (
            lambda m: m["checkpoints"]["robust_0p4"]["training"]["config"]["experiment"].update(objective="arimoto"),
            "objective mismatch",
        ),
        (lambda m: m.update(spce_likelihood=m["config"]["model"]), "scoring model"),
        (lambda m: m["policies"][1].update(alpha=0.5), "not configured"),
        (lambda m: m.update(numerics={"enable_x64": True}), "numerics"),
        (lambda m: m.update(policy_actions="stochastic"), "deterministic"),
    ],
)
def test_rejects_mismatched_evaluations(study, tmp_path, mutation, message):
    directory = cohort(study, tmp_path, 1, 11, edit=mutation)
    with pytest.raises(ValueError, match=message):
        report.aggregate(study, [directory], expected_seeds=[1], expected_banks=[11], draws=16)


def test_rejects_float32_scores_and_mixed_recipes(study, tmp_path):
    first = cohort(study, tmp_path / "a", 1, 11)
    second = cohort(study, tmp_path / "b", 1, 12, configure=lambda c: c["inference"].update(num_particles=64))
    with pytest.raises(ValueError, match="configurations differ"):
        report.aggregate(study, [first, second], expected_seeds=[1], expected_banks=[11, 12], draws=16)
    rewrite_arrays(first, lambda a: a.update(spce_utilities=a["spce_utilities"].astype(np.float32)))
    with pytest.raises(ValueError, match="float64"):
        report.aggregate(study, [first], expected_seeds=[1], expected_banks=[11], draws=16)


def test_old_numerics_names_are_normalized(study, tmp_path):
    numerics = {"jax_enable_x64": True, "jax_default_matmul_precision": "highest"}
    first = cohort(study, tmp_path / "a", 1, 11, edit=lambda m: m.update(numerics=numerics))
    second = cohort(study, tmp_path / "b", 1, 12)
    result = report.aggregate(study, [first, second], expected_seeds=[1], expected_banks=[11, 12], draws=16)
    assert result["configuration"]["numerics"] == {"enable_x64": True, "matmul_precision": "highest"}


def test_one_deployment_condition_per_report(tmp_path):
    study = load_study("location_bias")
    first = cohort(study, tmp_path / "a", 1, 11)
    second = cohort(study, tmp_path / "b", 1, 12, configure=lambda c: c["truth"].update(observation_bias=-1.5))
    with pytest.raises(ValueError, match="one deployment condition"):
        report.aggregate(study, [first, second], expected_seeds=[1], expected_banks=[11, 12], draws=16)


@pytest.mark.parametrize("parameter_roundoff", [False, True])
def test_duplicate_rounding_is_recorded_but_changed_scores_fail(study, tmp_path, parameter_roundoff):
    first = cohort(study, tmp_path / "original", 1, 11)
    second = cohort(study, tmp_path / "extension", 1, 11)

    def change(arrays):
        if parameter_roundoff:
            arrays["true_parameters"] = np.nextafter(arrays["true_parameters"], np.inf)
            arrays["spce_utilities"] += 3e-11
        else:
            arrays["spce_utilities"] += 2 * np.finfo(np.float64).eps

    rewrite_arrays(second, change)
    cells, _, inputs = report.collect_evaluations(study, [first, second])
    with np.load(first / "metrics.npz") as data:
        for i, policy_id in enumerate(data["policy_id"]):
            (cell,) = cells.values()
            np.testing.assert_array_equal(cell[policy_id]["scores"], data["spce_utilities"][i])
    assert inputs[1]["duplicate_score_roundoff"]
    assert (inputs[1]["bank_parameter_roundoff_max_absolute"] > 0) == parameter_roundoff
    rewrite_arrays(second, lambda a: a["spce_utilities"].__setitem__((0, 0), a["spce_utilities"][0, 0] + 1e-8))
    with pytest.raises(ValueError, match="conflicting duplicate cohort"):
        report.collect_evaluations(study, [first, second])


def test_duplicate_score_tolerance_requires_recorded_parameter_roundoff():
    scores = np.array([-1.0, 0.0, 4.0, 12.0])
    eps = np.finfo(np.float64).eps
    assert report._same_saved_scores(scores, scores + eps)
    assert not report._same_saved_scores(scores, scores + 3e-11)
    assert report._same_saved_scores(scores, scores + 3e-11, parameter_roundoff=eps)
    assert not report._same_saved_scores(scores, scores + 1e-8, parameter_roundoff=eps)
    assert not report._same_saved_scores(scores, scores[:, None])


def test_unpaired_banks_and_weights_are_rejected(study, tmp_path):
    first = cohort(study, tmp_path / "a", 1, 11)
    options = dict(expected_seeds=[1, 2], expected_banks=[11], draws=16)
    moved = cohort(study, tmp_path / "b", 2, 11, edit=lambda m: m.update(rollout_key=[0, 12]))
    with pytest.raises(ValueError, match="shared bank"):
        report.aggregate(study, [first, moved], **options)
    unkeyed = cohort(study, tmp_path / "c", 2, 11, edit=lambda m: m.update(rollout_key=None))
    if SHAPES[study.__name__.split(".")[-2]][2]:
        report.aggregate(study, [first, unkeyed], **options)
    else:
        with pytest.raises(ValueError, match="neither a rollout key"):
            report.aggregate(study, [first, unkeyed], **options)
    retrained = cohort(
        study, tmp_path / "d", 1, 12, edit=lambda m: m["checkpoints"]["robust_0p4"].update(policy_sha256="changed")
    )
    with pytest.raises(ValueError, match="weights differ"):
        report.aggregate(study, [first, retrained], expected_seeds=[1], expected_banks=[11, 12], draws=16)


def test_location_banks_pair_by_residuals_without_rollout_keys(tmp_path):
    study = load_study("location_bias")
    first = cohort(study, tmp_path / "a", 1, 11, edit=lambda m: m.update(rollout_key=None))
    second = cohort(study, tmp_path / "b", 2, 11)
    report.aggregate(study, [first, second], expected_seeds=[1, 2], expected_banks=[11], draws=16)
    rewrite_arrays(second, lambda a: a.update(true_standardized_residuals=a["true_standardized_residuals"] + 1e-9))
    with pytest.raises(ValueError, match="shared bank"):
        report.aggregate(study, [first, second], expected_seeds=[1, 2], expected_banks=[11], draws=16)

    def unpair(arrays):
        residuals = arrays["true_standardized_residuals"].copy()
        residuals[1] += 1e-9
        arrays["true_standardized_residuals"] = residuals

    rewrite_arrays(first, unpair)
    with pytest.raises(ValueError, match="not paired"):
        report.collect_evaluations(study, [first])


@pytest.mark.parametrize(
    "field,change,accepted",
    [
        ("true_parameters", "roundoff", True),
        ("true_parameters", "different_sample", False),
        ("true_parameters", "near_zero", False),
        ("contrast_parameters", "roundoff", False),
    ],
)
def test_shared_bank_roundoff_is_narrow_and_recorded(study, tmp_path, field, change, accepted):
    first = cohort(study, tmp_path / "a", 1, 11)
    second = cohort(study, tmp_path / "b", 2, 11)
    if change == "near_zero":
        rewrite_arrays(first, lambda a: a[field].__setitem__((0, 0), 0.0))

    def edit(arrays):
        if change == "roundoff":
            arrays[field] = np.nextafter(arrays[field], np.inf)
        elif change == "different_sample":
            arrays[field][0, 0] += 1e-12
        else:
            arrays[field][0, 0] = 1e-20

    rewrite_arrays(second, edit)
    options = dict(expected_seeds=[1, 2], expected_banks=[11], draws=16)
    if accepted:
        result = report.aggregate(study, [first, second], **options)
        assert result["inputs"][0]["bank_parameter_roundoff_max_absolute"] == 0
        assert 0 < result["inputs"][1]["bank_parameter_roundoff_max_absolute"] < 1e-15
    else:
        with pytest.raises(ValueError, match="shared bank"):
            report.aggregate(study, [first, second], **options)


def test_report_cli_writes_a_complete_report(study, tmp_path):
    dirs = [cohort(study, tmp_path, s, 11) for s in (1, 2)]
    output = tmp_path / "report"
    argv = ["--study", study.__name__.split(".")[-2], "--evaluation-dir", *map(str, dirs)]
    argv += ["--expected-seeds", "1", "2", "--expected-banks", "11", "--policy-id", "nominal", "--policy-id", "oracle"]
    result = report.main([*argv, "--bootstrap-draws", "16", "--output-dir", str(output)])
    assert [row["policy_id"] for row in result["rows"]] == ["nominal", "oracle"]
    verify_checksums(output)
    assert (output / "RESULTS.md").read_text().startswith(f"# {result['study']}:")


def test_cvar_analysis_writes_a_complete_bundle(study, tmp_path):
    from experiments import cvar

    dirs = [cohort(study, tmp_path, s, b) for s in (1, 2) for b in (11, 12)]
    output = tmp_path / "cvar"
    rows = cvar.analyze(study, dirs, output, training_seeds=[1, 2], evaluation_seeds=[11, 12], draws=16)
    assert [row["policy_id"] for row in rows] == ["nominal", "robust_0p4", "oracle"]
    assert rows[1]["mean_gain_nats"] == pytest.approx(0.5)
    assert all(tail["gain_over_nominal_nats"] == pytest.approx(0.5) for tail in rows[1]["tails"])
    verify_checksums(output)
    plan = json.loads((output / "plan.json").read_text())
    assert plan["study"] == study.__name__.split(".")[-2] and plan["num_trajectories_per_cell"] == 4
    assert (output / "analysis_source/experiments/cvar.py").is_file()
    with np.load(output / "pointwise_scores.npz") as data:
        assert data["spce_utilities"].shape == (3, 2, 2, 4)
    with pytest.raises(FileExistsError):
        cvar.analyze(study, dirs, output, training_seeds=[1, 2], evaluation_seeds=[11, 12], draws=16)
