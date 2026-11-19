"""Aggregate matched evaluations of one study over training seeds and evaluation banks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import crossed_bootstrap_means
from experiments.shared.statistics import paired_mean_summary
from experiments.shared.study import CONFIG_SECTIONS
from experiments.shared.study import STUDIES
from experiments.shared.study import Study
from experiments.shared.study import check_training_record
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import load_study
from experiments.shared.study import study_name

EPS = float(np.finfo(np.float64).eps)
SAVED_ARRAYS = ("spce_utilities", "true_parameters", "contrast_parameters", "observations", "designs")
RESIDUALS = "true_standardized_residuals"
RESIDUAL_ATOL = 1e-12
# The first CES campaigns recorded the JAX option names.
NUMERICS = {"jax_enable_x64": "enable_x64", "jax_default_matmul_precision": "matmul_precision"}


def _require(condition, message):
    """Raise ``ValueError`` with ``message`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


def _array_hash(value):
    """Dtype, shape and SHA-256 digest of an array."""
    value = np.ascontiguousarray(value)
    return value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest()


def _same_saved_scores(first, second, *, parameter_roundoff=0.0):
    """Check that duplicate score vectors differ at most by float64 rounding.

    The absolute tolerance widens to 1e-10 only after a recorded bank-parameter roundoff, which CES's
    narrow rating likelihood amplifies to about 1e-11 nats.
    """
    atol = 1e-10 if parameter_roundoff > 0 else 8 * EPS
    return np.shape(first) == np.shape(second) and np.allclose(first, second, rtol=8 * EPS, atol=atol)


def _signature(study, config, meta):
    """Training recipe, evaluation sizes and numerics that every aggregated evaluation must share."""
    numerics = {NUMERICS.get(name, name): value for name, value in meta["numerics"].items()}
    _require(numerics.keys() == {"enable_x64", "matmul_precision"}, "unknown evaluation numerics")
    return {
        **{section: config[section] for section in CONFIG_SECTIONS},
        "model": study.model_settings(config["model"]),
        "objective": config["experiment"]["objective"],
        "num_trajectories": config["evaluation"]["num_trajectories"],
        "num_spce_samples": config["evaluation"]["num_spce_samples"],
        "policy_actions": meta["policy_actions"],
        "split": meta["split"],
        "numerics": numerics,
    }


def _load_arrays(directory, meta, signature, *, horizon):
    """Load the saved scores, bank and trajectories of one evaluation and check their shapes."""
    with np.load(directory / "metrics.npz", allow_pickle=False) as data:
        _require(json.loads(str(data["metadata_json"].item())) == meta, "NPZ metadata differs")
        ids = data["policy_id"].tolist()
        arrays = {name: data[name] for name in (*SAVED_ARRAYS, RESIDUALS) if name in data.files}
    _require(ids == [p["policy_id"] for p in meta["policies"]] and len(set(ids)) == len(ids), "policy identities differ")
    _require("nominal" in ids, "missing nominal policy")
    _require(
        all(value.dtype == np.float64 and np.isfinite(value).all() for value in arrays.values()),
        "saved values must be finite float64",
    )
    p, n, k = len(ids), signature["num_trajectories"], signature["num_spce_samples"]
    d = arrays["true_parameters"].shape[-1]
    shapes = {
        "spce_utilities": (p, n),
        "true_parameters": (n, d),
        "contrast_parameters": (k - 1, d),
        "observations": (p, n, horizon + 1, arrays["observations"].shape[-1]),
        "designs": (p, n, horizon, arrays["designs"].shape[-1]),
        RESIDUALS: (p, n, horizon),
    }
    _require(all(arrays[name].shape == shapes[name] for name in arrays), "invalid saved array shapes")
    return arrays


def _bank_roundoff(reference, bank):
    """Check that two evaluations share one bank and return the generating-parameter roundoff between them.

    Contrasts must match exactly, and rollout keys and true-model residuals wherever both evaluations record them.
    Separate float64 JIT executions may round the prior transform of the generating parameters within 4 epsilon.
    """
    message = "shared bank contrasts, rollouts or generating parameters differ"
    _require(bank["contrasts"] == reference["contrasts"], message)
    paired = False
    if bank["rollout_key"] is not None and reference["rollout_key"] is not None:
        _require(bank["rollout_key"] == reference["rollout_key"], message)
        paired = True
    if bank["residuals"] is not None and reference["residuals"] is not None:
        _require(np.allclose(bank["residuals"], reference["residuals"], rtol=0, atol=RESIDUAL_ATOL), message)
        paired = True
    _require(paired, "shared bank pairing needs rollout keys or true-model residuals in both evaluations")
    parameters, first = bank["parameters"], reference["parameters"]
    if _array_hash(parameters) == _array_hash(first):
        return 0.0
    _require(np.allclose(parameters, first, rtol=4 * EPS, atol=0), message)
    return float(np.max(np.abs(parameters - first)))


def collect_evaluations(study: Study, directories) -> tuple[dict, dict, list[dict]]:
    """Validate completed evaluations and merge them into cells of matched policy scores.

    Args:
        study: Study
            Study hooks.
        directories
            Completed evaluation directories; the first cohort of a duplicated policy is retained.

    Returns:
        tuple[dict, dict, list[dict]]
            Policy scores keyed by (condition, training seed, bank), the shared evaluation signature, and
            one record per input directory.
    """
    cells, inputs, banks, weights = {}, [], {}, {}
    reference = None
    for directory in map(Path, directories):
        meta = json.loads((directory / "metadata.json").read_text())
        _require(
            (directory / "_SUCCESS").is_file() and meta.get("status") == "complete",
            f"incomplete evaluation: {directory}",
        )
        verify_checksums(directory)
        config = meta["config"]
        truth = study.model_settings(meta["dgp"])
        _require(
            all(
                study.model_settings(settings) == truth
                for settings in (config["truth"], meta["spce_likelihood"], meta["spce_contrast_prior"])
            ),
            "true scoring model mismatch",
        )
        condition = study.deployment_condition(config["model"], meta["dgp"])
        signature = _signature(study, config, meta)
        _require(signature["policy_actions"] == "deterministic mean", "deterministic policies required")
        _require(reference is None or signature == reference, "evaluation/training configurations differ")
        reference = signature
        seed, bank = config["experiment"]["seed"], meta["evaluation_seed"]
        arrays = _load_arrays(directory, meta, signature, horizon=config["training"]["num_time_steps"])
        residuals = arrays.get(RESIDUALS)
        if residuals is not None:
            _require(
                np.allclose(residuals, residuals[0], rtol=0, atol=RESIDUAL_ATOL),
                "policy observation noise is not paired",
            )
        record = {
            "contrasts": _array_hash(arrays["contrast_parameters"]),
            "parameters": arrays["true_parameters"],
            "rollout_key": meta.get("rollout_key"),
            "residuals": None if residuals is None else residuals[0],
        }
        _require(
            record["rollout_key"] is not None or record["residuals"] is not None,
            "evaluation records neither a rollout key nor true-model residuals",
        )
        roundoff = _bank_roundoff(banks[bank], record) if bank in banks else 0.0
        banks.setdefault(bank, record)
        configured = {spec.policy_id: spec for spec in configured_policy_specs(study, config)}
        cell = cells.setdefault((condition, seed, bank), {})
        duplicates = []
        for i, recorded in enumerate(meta["policies"]):
            spec = configured.get(recorded["policy_id"])
            _require(
                spec is not None
                and {**recorded, "train_model": study.model_settings(recorded["train_model"])} == asdict(spec),
                f"policy {recorded['policy_id']} is not configured: {directory}",
            )
            checkpoint = meta["checkpoints"][spec.policy_id]
            check_training_record(study, config, spec, checkpoint["training"], source=directory)
            checksum = checkpoint["policy_sha256"]
            _require(
                weights.setdefault((condition, seed, spec.policy_id), checksum) == checksum,
                f"policy weights differ across banks: {directory}, {spec.policy_id}",
            )
            item = {
                "alpha": spec.alpha,
                "scores": arrays["spce_utilities"][i],
                "checkpoint": checksum,
                "paths": tuple(_array_hash(arrays[name][i]) for name in ("observations", "designs")),
                "parameter_roundoff": roundoff,
            }
            first = cell.setdefault(spec.policy_id, item)
            if first is item:
                continue
            tolerance = max(first["parameter_roundoff"], roundoff)
            _require(
                all(first[name] == item[name] for name in ("alpha", "checkpoint", "paths"))
                and _same_saved_scores(first["scores"], item["scores"], parameter_roundoff=tolerance),
                f"conflicting duplicate cohort: {directory}, {spec.policy_id}",
            )
            if not np.array_equal(first["scores"], item["scores"]):
                duplicates.append(
                    {
                        "policy_id": spec.policy_id,
                        "max_absolute_difference": float(np.max(np.abs(first["scores"] - item["scores"]))),
                        "rtol": 8 * EPS,
                        "atol": 1e-10 if tolerance > 0 else 8 * EPS,
                        "parameter_roundoff_max_absolute": tolerance,
                        "retained": "first verified cohort",
                    }
                )
        inputs.append(
            {
                "path": str(directory.resolve()),
                study.CONDITION_KEY: condition,
                "seed": seed,
                "bank": bank,
                "metadata_sha256": file_hash(directory / "metadata.json"),
                "metrics_sha256": file_hash(directory / "metrics.npz"),
                "bank_parameter_roundoff_max_absolute": roundoff,
                "duplicate_score_roundoff": duplicates,
            }
        )
    _require(bool(cells), "no complete evaluations")
    return cells, reference, inputs


def _interval(samples, *, draws, seed):
    """95% bootstrap interval and its scope for samples with axes (training seed, bank, trajectory)."""
    means = samples.mean(axis=-1)
    if min(means.shape) >= 2:
        values = crossed_bootstrap_means(means, num_draws=draws, seed=seed)["joint"]
        return np.quantile(values, [0.025, 0.975]).tolist(), "crossed training-seed/evaluation-bank bootstrap"
    if means.shape[0] >= 2:
        values, scope = means[:, 0], "training seeds; conditional on one evaluation bank"
    elif means.shape[1] >= 2:
        values, scope = means[0], "evaluation banks; conditional on one training seed"
    else:
        values, scope = samples[0, 0], "trajectories; conditional on one policy and one bank"
    result = paired_mean_summary(values[None], num_draws=draws, seed=seed)[0]
    return [result["lower"], result["upper"]], scope


class MatchedScores(NamedTuple):
    """Matched sPCE of every policy on a complete training-seed by bank grid.

    Attributes:
        condition: float | str
            Deployment condition.
        policy_ids: list[str]
            Nominal first, robust policies by decreasing alpha, then the oracle.
        alphas: list[float]
            Robustness parameter of each policy.
        scores: np.ndarray
            Trajectory sPCE with axes (training seed, bank, policy, trajectory).
        configuration: dict
            Shared evaluation signature.
        inputs: list[dict]
            One record per evaluation directory.
    """

    condition: float | str
    policy_ids: list[str]
    alphas: list[float]
    scores: np.ndarray
    configuration: dict
    inputs: list[dict]


def matched_scores(
    study: Study,
    directories,
    *,
    expected_seeds: list[int],
    expected_banks: list[int],
    policy_ids: list[str] | None = None,
    require_oracle: bool = False,
) -> MatchedScores:
    """Collect the evaluations of one deployment condition into matched scores on a complete grid.

    Args:
        study: Study
            Study hooks.
        directories
            Completed evaluation directories of one deployment condition.
        expected_seeds: list[int]
            Training seeds that must all be present.
        expected_banks: list[int]
            Evaluation banks that must all be present.
        policy_ids: list[str] | None
            Policies to keep, including ``nominal``; all by default.
        require_oracle: bool
            Require an oracle policy.

    Returns:
        MatchedScores
            Scores and provenance of the selected policies.
    """
    for label, values in (("training seeds", expected_seeds), ("evaluation banks", expected_banks)):
        _require(values and len(set(values)) == len(values), f"{label} must be nonempty and unique")
    if policy_ids is not None:
        _require(policy_ids and len(set(policy_ids)) == len(policy_ids), "policy_ids must be nonempty and unique")
        _require("nominal" in policy_ids, "policy selection requires nominal")
    cells, configuration, inputs = collect_evaluations(study, directories)
    conditions = {key[0] for key in cells}
    _require(len(conditions) == 1, f"a report covers one deployment condition, got {sorted(conditions)}")
    (condition,) = conditions
    expected = {(condition, seed, bank) for seed in expected_seeds for bank in expected_banks}
    _require(
        set(cells) == expected,
        f"incomplete or extra seed/bank grid: missing={expected - set(cells)}, extra={set(cells) - expected}",
    )
    if policy_ids is not None:
        for key, cell in cells.items():
            missing = set(policy_ids) - set(cell)
            _require(not missing, f"requested policies missing in cell {key}: {sorted(missing)}")
            cells[key] = {name: item for name, item in cell.items() if name in policy_ids}
    first = cells[condition, expected_seeds[0], expected_banks[0]]
    ids = sorted(first, key=lambda name: (name != "nominal", name == "oracle", -first[name]["alpha"], name))
    _require(not require_oracle or "oracle" in ids, "missing oracle policy")
    _require(all(set(cell) == set(ids) for cell in cells.values()), "policy sets differ across seeds/banks")
    scores = np.asarray(
        [[[cells[condition, s, b][name]["scores"] for name in ids] for b in expected_banks] for s in expected_seeds]
    )
    return MatchedScores(condition, ids, [first[name]["alpha"] for name in ids], scores, configuration, inputs)


def aggregate(
    study: Study,
    directories,
    *,
    expected_seeds: list[int],
    expected_banks: list[int],
    policy_ids: list[str] | None = None,
    require_oracle: bool = False,
    draws: int = 8192,
    bootstrap_seed: int = 90871,
) -> dict:
    """Summarize sPCE, gain over nominal and regret to the oracle on a complete training-seed by bank grid.

    Args:
        study: Study
            Study hooks.
        directories
            Completed evaluation directories of one deployment condition.
        expected_seeds: list[int]
            Training seeds that must all be present.
        expected_banks: list[int]
            Evaluation banks that must all be present.
        policy_ids: list[str] | None
            Policies to report, including ``nominal``; all by default.
        require_oracle: bool
            Require an oracle policy.
        draws: int
            Number of bootstrap replicates.
        bootstrap_seed: int
            Random seed for the bootstrap.

    Returns:
        dict
            Per-policy rows with 95% intervals, per-cell means, the shared configuration and the inputs.
    """
    _require(type(draws) is int and draws > 0, "bootstrap draws must be positive")
    matched = matched_scores(
        study,
        directories,
        expected_seeds=expected_seeds,
        expected_banks=expected_banks,
        policy_ids=policy_ids,
        require_oracle=require_oracle,
    )
    ids, cube, condition = matched.policy_ids, matched.scores, matched.condition
    baseline = cube[:, :, ids.index("nominal")]
    oracle = cube[:, :, ids.index("oracle")] if "oracle" in ids else None
    rows, cell_rows = [], []
    for i, (name, alpha) in enumerate(zip(ids, matched.alphas, strict=True)):
        scores = cube[:, :, i]
        gain = scores - baseline
        mean_ci, scope = _interval(scores, draws=draws, seed=bootstrap_seed)
        gain_ci, _ = _interval(gain, draws=draws, seed=bootstrap_seed)
        row = {
            study.CONDITION_KEY: condition,
            "policy_id": name,
            "alpha": alpha,
            "spce_mean": float(scores.mean()),
            "spce_interval_95": mean_ci,
            "gain_nats": float(gain.mean()),
            "gain_interval_95": gain_ci,
            "per_seed_spce": scores.mean(axis=(1, 2)).tolist(),
            "per_seed_gains": gain.mean(axis=(1, 2)).tolist(),
            "positive_seed_count": int(np.sum(gain.mean(axis=(1, 2)) > 0)),
            "interval_scope": scope,
            "regret_nats": None,
            "regret_interval_95": None,
        }
        if oracle is not None:
            row["regret_nats"] = float((oracle - scores).mean())
            row["regret_interval_95"], _ = _interval(oracle - scores, draws=draws, seed=bootstrap_seed)
        rows.append(row)
        for si, seed in enumerate(expected_seeds):
            for bi, bank in enumerate(expected_banks):
                cell_rows.append(
                    {
                        study.CONDITION_KEY: condition,
                        "training_seed": seed,
                        "evaluation_seed": bank,
                        "policy_id": name,
                        "alpha": alpha,
                        "spce_mean": float(scores[si, bi].mean()),
                    }
                )
    return {
        "study": study_name(study),
        study.CONDITION_KEY: condition,
        "training_seeds": expected_seeds,
        "evaluation_seeds": expected_banks,
        "configuration": matched.configuration,
        "rows": rows,
        "cells": cell_rows,
        "inputs": matched.inputs,
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "information_note": "Finite-K true-model sPCE, not converged EIG. Regret is the gap to a learned true-model policy, not a certified optimum; negative gaps are retained.",
        "uncertainty_note": "Training seeds and banks receive equal weight. Crossed intervals resample their means; with one bank, uncertainty is conditional on that bank. Split names do not establish independence.",
    }


def write_report(study: Study, result: dict, output: Path | str) -> Path:
    """Write the summary as JSON, CSV and Markdown, then mark the report complete.

    Args:
        study: Study
            Study hooks.
        result: dict
            Output of ``aggregate``.
        output: Path | str
            New report directory.

    Returns:
        Path
            The report directory.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", result)
    for filename, rows in (("summary.csv", result["rows"]), ("cells.csv", result["cells"])):
        flattened = []
        for row in rows:
            item = {}
            for key, value in row.items():
                if key.endswith("interval_95"):
                    item[key + "_lower"], item[key + "_upper"] = value if value is not None else (None, None)
                elif not isinstance(value, list):
                    item[key] = value
            flattened.append(item)
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
            writer.writeheader()
            writer.writerows(flattened)
    lines = [
        f"# {result['study']}: {study.CONDITION_KEY} {result[study.CONDITION_KEY]}",
        "",
        result["information_note"],
        "",
        result["uncertainty_note"],
        "",
        "| Policy | Mean sPCE | Gain over nominal | Regret to learned oracle |",
        "|---|---:|---:|---:|",
    ]
    for row in result["rows"]:
        regret = "—" if row["regret_nats"] is None else f"{row['regret_nats']:.4f}"
        lines.append(f"| {row['policy_id']} | {row['spce_mean']:.4f} | {row['gain_nats']:+.4f} | {regret} |")
    lines += [
        "",
        "All values are in nats. See summary.csv for intervals and summary.json for individual training-seed results.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    mark_complete(output, required=("summary.json", "summary.csv", "cells.csv", "RESULTS.md"))
    return output


def main(argv: list[str] | None = None) -> dict:
    """Aggregate saved evaluations of one study into a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--evaluation-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--expected-banks", type=int, nargs="+", required=True)
    parser.add_argument("--policy-id", action="append", help="policy to report, including nominal; all by default")
    parser.add_argument("--require-oracle", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=8192)
    parser.add_argument("--bootstrap-seed", type=int, default=90871)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(f"report output already exists: {args.output_dir}")
    study = load_study(args.study)
    result = aggregate(
        study,
        args.evaluation_dir,
        expected_seeds=args.expected_seeds,
        expected_banks=args.expected_banks,
        policy_ids=args.policy_id,
        require_oracle=args.require_oracle,
        draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
    )
    write_report(study, result, args.output_dir)
    print(json.dumps({"output_dir": str(args.output_dir), "rows": len(result["rows"])}))
    return result


if __name__ == "__main__":
    main()
