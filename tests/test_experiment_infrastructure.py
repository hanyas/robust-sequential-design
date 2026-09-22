"""Study-independent checks for reproducible experiment execution."""

import json
from pathlib import Path

import numpy as np
import pytest
from jax import random

from experiments.run import load_plan
from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import fingerprint
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.sampling import scenario_keys
from experiments.shared.statistics import bootstrap_indices
from experiments.shared.statistics import paired_mean_summary


def test_completion_requires_outputs_and_detects_later_changes(tmp_path: Path):
    with pytest.raises(ValueError, match="incomplete artifacts"):
        mark_complete(tmp_path, required=("scores.json",))
    assert not (tmp_path / "_SUCCESS").exists()
    write_json(tmp_path / "scores.json", {"score": 3.0})
    mark_complete(tmp_path, required=("scores.json",))
    verify_checksums(tmp_path)
    write_json(tmp_path / "scores.json", {"score": 4.0})
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksums(tmp_path)


def test_invalid_json_cannot_replace_a_valid_artifact(tmp_path: Path):
    path = tmp_path / "config.json"
    write_json(path, {"seed": 37})
    with pytest.raises(ValueError):
        write_json(path, {"seed": float("nan")})
    assert json.loads(path.read_text()) == {"seed": 37}
    assert list(tmp_path.iterdir()) == [path]


def test_manifest_rejects_changed_config_and_edited_tasks(tmp_path: Path):
    config = tmp_path / "config.toml"
    config.write_text("seed = 37\n")
    task = {
        "config_path": str(config),
        "config_sha256": file_hash(config),
        "module": "experiments.studies.linear_prior_contamination.train",
    }
    plan = {
        "schema_version": 1,
        "study": "linear_prior_contamination",
        "tasks": [task],
        "tasks_sha256": fingerprint([task]),
    }
    path = tmp_path / "manifest.json"
    write_json(path, plan)
    assert load_plan(path)["tasks"] == [task]
    config.write_text("seed = 38\n")
    with pytest.raises(ValueError, match="configuration changed"):
        load_plan(path)
    task["module"] = "unexpected.module"
    write_json(path, plan)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_plan(path)


def test_paired_resampling_preserves_constant_policy_differences():
    values = np.asarray([[1.0, 9.0, 3.0, 6.0], [6.0, 14.0, 8.0, 11.0]])
    summaries = paired_mean_summary(values, num_draws=257, seed=23)
    for key in ("mean", "lower", "upper"):
        assert summaries[1][key] - summaries[0][key] == pytest.approx(5.0)
    for _, _, indices in bootstrap_indices(4, 257, 23):
        assert np.all(values[1][indices] - values[0][indices] == 5.0)


@pytest.mark.parametrize("compact", [False, True])
def test_bootstrap_preserves_historical_rng_across_chunk_boundaries(compact: bool):
    dtype = np.uint16 if compact else np.int64
    expected = np.random.default_rng(37).integers(0, 17, size=(257, 17), dtype=dtype)
    actual = np.concatenate([indices for _, _, indices in bootstrap_indices(17, 257, 37, compact=compact)])
    np.testing.assert_array_equal(actual, expected)


def test_scenario_selection_keeps_original_keys():
    full = {index: scenario_keys(1337, index, count=3) for index in range(4)}
    for index in (1, 3):
        selected = scenario_keys(1337, index, count=3)
        np.testing.assert_array_equal(selected, full[index])
        assert not np.array_equal(selected[0], selected[1])
    np.testing.assert_array_equal(full[3], random.split(random.fold_in(random.PRNGKey(1337), 3), 3))
