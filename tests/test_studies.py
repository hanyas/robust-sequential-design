"""Study hooks, configuration, policy roles and checkpoint-loading checks for both paper studies."""

import copy
from dataclasses import asdict

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import train
from experiments.shared.artifacts import write_json
from experiments.shared.study import STUDIES
from experiments.shared.study import Study
from experiments.shared.study import checkpoint_name
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import deployment
from experiments.shared.study import entropy_settings
from experiments.shared.study import load_policy
from experiments.shared.study import load_study
from experiments.shared.study import objectives_compatible
from experiments.shared.study import read_config
from experiments.shared.study import robust_policy_id
from experiments.shared.study import study_name

INACTIVE = {
    "location_bias": {"contamination_prob": 0.0, "outlier_scale": 2.0},
    "ces_contamination": {"logit_bias": 0.0, "contamination_prob": 0.0, "outlier_logit_scale": 8.0},
}


@pytest.fixture(params=STUDIES)
def study(request):
    return load_study(request.param)


def test_both_studies_provide_the_hooks(study):
    assert isinstance(study, Study)
    assert study_name(study) in STUDIES
    with pytest.raises(ValueError, match="unknown study"):
        load_study("linear_prior_contamination")


def test_training_uses_the_paper_recipe(study):
    config = read_config(study)
    kwargs = train.training_kwargs(config)
    assert kwargs["num_learning_epochs"] == 5000 and kwargs["num_time_steps"] == 10
    assert kwargs["entropy_init_mult"] == 0.2
    assert kwargs["entropy_learning_rate"] == 1e-4
    assert kwargs["entropy_decay_rate"] == 0.0007
    assert kwargs["discount"] == (0.99 if study.BENCHMARK == "location" else 1.0)
    specs = configured_policy_specs(study, config)
    assert [spec.policy_id for spec in specs] == ["nominal", *(f"robust_0p{i}" for i in range(9, 1, -1)), "oracle"]
    assert robust_policy_id(0.6) == "robust_0p6"
    assert [checkpoint_name(spec, "arimoto") for spec in (specs[0], specs[2], specs[-1])] == [
        "nominal", "arimoto_alpha_0p8", "oracle",
    ]


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "learned", "learning_rate": 0},
        {"mode": "learned", "decay_rate": -0.1},
        {"mode": "learned", "init_value": float("nan")},
        {"mode": "learned", "hold_epochs": 10},
        {"mode": "cosine", "init_value": 0.1},
    ],
)
def test_invalid_entropy_settings_fail_before_training(settings):
    with pytest.raises(ValueError):
        entropy_settings({"entropy": settings})


def test_inactive_legacy_settings_are_dropped(study):
    model = read_config(study)["model"]
    inactive = INACTIVE[study_name(study)]
    assert study.model_settings({**inactive, **model}) == study.model_settings(model)
    for name, value in inactive.items():
        with pytest.raises(ValueError, match="not supported"):
            study.model_settings({**model, name: value + 0.5})


def test_deployment_condition_rejects_controls_and_other_changes(study):
    config = read_config(study)
    expected = -2.0 if study.BENCHMARK == "location" else "binary"
    assert study.deployment_condition(config["model"], config["truth"]) == expected
    with pytest.raises(ValueError):
        study.deployment_condition(config["model"], config["model"])
    changed = dict(config["truth"])
    if study.BENCHMARK == "location":
        changed["noise_scale"] = 0.7
    else:
        changed["tau"] = 0.01
    with pytest.raises(ValueError):
        study.deployment_condition(config["model"], changed)


def test_truth_shifts_only_the_location_mean():
    study = load_study("location_bias")
    config = read_config(study)
    theta, obs, design = jnp.asarray([0.2, -0.1, 1.2, 0.3]), jnp.zeros(1), jnp.asarray([0.1, 0.2])
    base = study.create_model(config["model"]).likelihood
    true = study.create_model(config["truth"]).likelihood
    np.testing.assert_array_equal(true.physical_design(design), base.physical_design(design))
    location = base.physical_design(design)
    np.testing.assert_allclose(true.model.mean(theta, location) - base.model.mean(theta, location), -2.0, atol=1e-6)
    assert true.model.noise_scale == base.model.noise_scale
    y = jnp.asarray([0.7])
    np.testing.assert_allclose(
        true.log_prob(y, theta, obs, design), base.log_prob(y + 2.0, theta, obs, design), atol=1e-6
    )
    specs = configured_policy_specs(study, config)
    assert all("observation_bias" not in spec.train_model for spec in specs if spec.role != "oracle")
    assert specs[-1].train_model["observation_bias"] == -2.0


def test_read_config_applies_and_validates_overrides(study):
    config = read_config(study, seed=7, objective="arimoto")
    assert config["experiment"]["seed"] == 7 and config["experiment"]["objective"] == "arimoto"
    with pytest.raises(ValueError):
        read_config(study, seed=-1)
    with pytest.raises(ValueError):
        read_config(study, objective="shannon")


def test_shared_alpha_one_baselines_serve_both_objectives():
    assert objectives_compatible("sibson", "arimoto", 1.0)
    assert objectives_compatible("arimoto", "sibson", 1.0)
    assert not objectives_compatible("sibson", "arimoto", 0.8)
    assert not objectives_compatible("unknown", "arimoto", 1.0)


def write_checkpoint(directory, config, spec, **fields):
    directory.mkdir(parents=True)
    metadata = {
        **asdict(spec),
        "training_seed": config["experiment"]["seed"],
        "training_dgp": spec.train_model,
        "config": copy.deepcopy(config),
        "checkpoint_kind": "final",
        "epoch": config["training"]["num_learning_epochs"],
        **fields,
    }
    write_json(directory / "results.json", metadata)
    (directory / "_SUCCESS").write_text("complete\n")
    return metadata


def test_loader_rejects_objective_change_before_loading_weights(study, tmp_path):
    config = read_config(study)
    spec = configured_policy_specs(study, config)[1]
    changed = copy.deepcopy(config)
    changed["experiment"]["objective"] = "arimoto"
    write_checkpoint(tmp_path / "run", changed, spec)
    with pytest.raises(ValueError, match="objective mismatch"):
        load_policy(study, config, spec, tmp_path / "run")


def test_loader_requires_a_full_budget_final_checkpoint(study, tmp_path):
    config = read_config(study)
    spec = configured_policy_specs(study, config)[1]
    write_checkpoint(tmp_path / "run", config, spec, checkpoint_kind="intermediate", epoch=500)
    with pytest.raises(ValueError, match="full-budget final"):
        load_policy(study, config, spec, tmp_path / "run")


def test_loader_canonicalizes_recorded_legacy_settings(study, tmp_path):
    config = read_config(study)
    spec = configured_policy_specs(study, config)[1]
    legacy = {**INACTIVE[study_name(study)], **spec.train_model}
    write_checkpoint(tmp_path / "run", config, spec, train_model=legacy, training_dgp=legacy)
    # Identity checks pass; loading then stops at the missing source manifest.
    with pytest.raises(ValueError, match="source manifest"):
        load_policy(study, config, spec, tmp_path / "run")


def test_clean_control_deploys_the_assumed_model_without_the_oracle(study, tmp_path):
    config = read_config(study)
    truth = copy.deepcopy(config["truth"])
    assert deployment(study, config) == (config, configured_policy_specs(study, config))
    deployed, specs = deployment(study, config, control=True)
    assert deployed["truth"] == config["model"] and config["truth"] == truth
    assert specs == configured_policy_specs(study, config)[:-1]
    assert [spec.role for spec in specs] == ["nominal"] + ["robust"] * (len(specs) - 1)
    # Policies trained for the misspecified truth pass their identity checks under the control.
    write_checkpoint(tmp_path / "run", config, specs[0])
    with pytest.raises(ValueError, match="source manifest"):
        load_policy(study, deployed, specs[0], tmp_path / "run")
    with pytest.raises(ValueError):
        deployment(study, deployed, control=True)


def test_training_cli_requires_a_configured_policy(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--study", "location_bias", "--policy-id", "robust_0p05", "--output-dir", str(tmp_path / "out")])
