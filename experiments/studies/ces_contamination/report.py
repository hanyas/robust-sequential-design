"""Report matched CES policies across training seeds and fixed evaluation banks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import crossed_bootstrap_means
from experiments.shared.statistics import paired_mean_summary
from experiments.studies.ces_contamination.study import model_settings


def _require(condition, message):
    """Raise ``ValueError`` with ``message`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


def _signature(config, *, alpha=None):
    """Training recipe that evaluations and checkpoints must share; alpha-one policies use ``shannon``."""
    return {
        **{key: config[key] for key in ("training", "inference", "policy", "critic", "entropy")},
        "model": model_settings(config["model"]),
        "objective": "shannon" if alpha == 1.0 else config["experiment"].get("objective", "sibson"),
    }


def _array_hash(value):
    """Dtype, shape and SHA-256 digest of an array."""
    import hashlib

    value = np.ascontiguousarray(value)
    return (value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest())


def _same_saved_scores(first, second, *, parameter_roundoff=0.):
    """Allow float64 reduction rounding when duplicate paths are identical."""
    tolerance = 8*np.finfo(np.float64).eps
    # CES's narrow response likelihood can amplify the separately verified
    # <=4-epsilon prior-transform rounding into ~1e-11 nats. This exception
    # applies only with recorded parameter roundoff and identical saved paths,
    # contrasts, rollout keys, and checkpoints. Keep the first score vector.
    atol = 1e-10 if parameter_roundoff > 0 else tolerance
    return np.asarray(first).shape == np.asarray(second).shape and np.allclose(first, second, rtol=tolerance, atol=atol)


def collect_evaluations(directories, *, conditions=None):
    """Validate and merge cohorts, keeping each condition/seed/bank cell separate.

    Args:
        directories
            Completed evaluation directories.
        conditions
            Conditions to keep, ``binary`` or ``control``; all by default.

    Returns:
        tuple[dict, dict, list[dict]]
            Policy scores keyed by (condition, training seed, bank), the shared evaluation signature, and
            one record per input directory.
    """
    cells, inputs, actor_hashes, banks = {}, [], {}, {}
    reference = None
    for directory in directories:
        directory = Path(directory)
        path = directory / "metadata.json"
        if not path.exists():
            path = directory / "summary.json"
        meta = json.loads(path.read_text())
        truth = model_settings(meta["dgp"])
        nominal = model_settings(meta["config"]["model"])
        condition = "control" if truth == nominal else "binary"
        if conditions is not None and condition not in conditions:
            continue
        _require(
            (directory / "_SUCCESS").is_file() and meta.get("status") == "complete",
            f"incomplete evaluation: {directory}",
        )
        verify_checksums(directory)
        config = meta["config"]
        nominal = model_settings(config["model"])
        _require(
            truth
            == model_settings(config["truth"])
            == model_settings(meta["spce_likelihood"])
            == model_settings(meta["spce_contrast_prior"]),
            "true scoring model mismatch",
        )
        _require(
            {k: v for k, v in truth.items() if k != "rating_num_levels"}
            == {k: v for k, v in nominal.items() if k != "rating_num_levels"}
            and (condition == "control" or truth.get("rating_num_levels") == 2),
            "the CES comparison may change only continuous ratings to binary responses",
        )
        settings = config["evaluation"]
        signature = {
            **_signature(config),
            "num_trajectories": settings["num_trajectories"],
            "num_spce_samples": settings["num_spce_samples"],
            "policy_actions": meta["policy_actions"],
            "split": meta.get("split", "historical"),
            "numerics": meta.get("numerics", "historical; see source provenance"),
        }
        _require(signature["policy_actions"] == "deterministic mean", "deterministic policies required")
        _require(reference is None or signature == reference, "evaluation/training configurations differ")
        reference = signature
        seed, bank = config["experiment"]["seed"], meta["evaluation_seed"]
        key = (condition, seed, bank)
        n, k, horizon = (
            signature["num_trajectories"],
            signature["num_spce_samples"],
            config["training"]["num_time_steps"],
        )
        with np.load(directory / "metrics.npz", allow_pickle=False) as data:
            _require(json.loads(str(data["metadata_json"].item())) == meta, "NPZ metadata differs")
            ids = data["policy_id"].tolist()
            _require(
                ids == [p["policy_id"] for p in meta["policies"]] and len(set(ids)) == len(ids),
                "policy identities differ",
            )
            _require("nominal" in ids, "missing nominal policy")
            arrays = {
                name: data[name]
                for name in (
                    "spce_utilities",
                    "true_parameters",
                    "contrast_parameters",
                    "observations",
                    "designs",
                )
            }
        _require(all(np.isfinite(value).all() for value in arrays.values()), "nonfinite saved values")
        # Historical arrays are float32; aggregate in float64 before subtracting
        # policies or averaging trajectories, as in the accepted analysis.
        arrays["spce_utilities"] = arrays["spce_utilities"].astype(np.float64)
        _require(arrays["spce_utilities"].shape == (len(ids), n), "invalid score shape")
        _require(
            arrays["true_parameters"].shape == (n, 5) and arrays["contrast_parameters"].shape == (k - 1, 5),
            "invalid parameter/contrast shapes",
        )
        _require(
            arrays["designs"].shape == (len(ids), n, horizon, 6)
            and arrays["observations"].shape == (len(ids), n, horizon + 1, 1),
            "invalid trajectory shapes",
        )
        bank_hashes = tuple(_array_hash(arrays[name]) for name in ("true_parameters", "contrast_parameters"))
        _require(meta.get("rollout_key") is not None, "missing shared rollout key")
        parameter_roundoff = 0.0
        if bank in banks:
            reference_hashes, reference_key, reference_parameters = banks[bank]
            message = "shared bank parameters, contrasts or rollout keys differ"
            _require(
                bank_hashes[1] == reference_hashes[1] and meta["rollout_key"] == reference_key,
                message,
            )
            if bank_hashes[0] != reference_hashes[0]:
                # Separate float64 JIT executions can round prior transforms
                # differently. Permit only a few machine epsilons relative to
                # the first bank, with no absolute tolerance near zero. Keys
                # and contrasts must still match exactly; saved data stay intact.
                parameters = arrays["true_parameters"]
                _require(
                    parameters.dtype == reference_parameters.dtype == np.dtype("float64")
                    and np.allclose(
                        parameters, reference_parameters,
                        rtol=4 * np.finfo(np.float64).eps, atol=0,
                    ),
                    message,
                )
                parameter_roundoff = float(np.max(np.abs(parameters - reference_parameters)))
        else:
            banks[bank] = (bank_hashes, meta["rollout_key"], arrays["true_parameters"])
        cell = cells.setdefault(key, {})
        duplicate_roundoff = []
        for i, spec in enumerate(meta["policies"]):
            name, role, alpha = spec["policy_id"], spec["role"], spec["alpha"]
            _require(role in ("nominal", "robust", "oracle"), "unknown policy role")
            _require(
                (role == "robust" and 0 < alpha < 1) or (role in ("nominal", "oracle") and alpha == 1),
                "invalid policy alpha",
            )
            _require(
                (name == "nominal") == (role == "nominal") and (name == "oracle") == (role == "oracle"),
                "policy name/role mismatch",
            )
            trained = meta["checkpoints"][name]["training"]
            expected_model = truth if role == "oracle" else nominal
            _require(
                model_settings(spec["train_model"])
                == expected_model
                == model_settings(trained["train_model"])
                == model_settings(trained["training_dgp"]),
                "policy training model mismatch (oracle must match this condition)",
            )
            _require(
                all(trained[field] == spec[field] for field in ("policy_id", "role", "alpha"))
                and trained["training_seed"] == seed,
                "checkpoint identity mismatch",
            )
            _require(
                _signature(trained["config"], alpha=alpha) == _signature(config, alpha=alpha),
                "checkpoint training recipe mismatch",
            )
            _require(
                trained["checkpoint_kind"] == "final" and trained["epoch"] == config["training"]["num_learning_epochs"],
                "only full-budget final checkpoints are supported",
            )
            identity = (seed, name, condition if role == "oracle" else None)
            checksum = meta["checkpoints"][name]["policy_sha256"]
            _require(
                identity not in actor_hashes or actor_hashes[identity] == (checksum, alpha),
                "policy weights or alpha differ across conditions/banks",
            )
            actor_hashes[identity] = checksum, alpha
            item = {
                "alpha": alpha,
                "role": role,
                "scores": arrays["spce_utilities"][i],
                "checkpoint": checksum,
                "paths": tuple(_array_hash(arrays[field][i]) for field in ("observations", "designs")),
                "parameter_roundoff": parameter_roundoff,
            }
            if name in cell:
                old = cell[name]
                _require(
                    all(old[field] == item[field] for field in ("alpha", "role", "checkpoint", "paths"))
                    and _same_saved_scores(old["scores"], item["scores"],parameter_roundoff=max(old["parameter_roundoff"],parameter_roundoff)),
                    f"conflicting duplicate cohort: {key}, {name}, {directory}",
                )
                if not np.array_equal(old["scores"], item["scores"]):
                    duplicate_roundoff.append({"policy_id":name,"max_absolute_difference":float(np.max(np.abs(old["scores"]-item["scores"]))),
                                               "rtol":8*np.finfo(np.float64).eps,
                                               "atol":1e-10 if max(old["parameter_roundoff"],parameter_roundoff)>0 else 8*np.finfo(np.float64).eps,
                                               "parameter_roundoff_max_absolute":max(old["parameter_roundoff"],parameter_roundoff),
                                               "retained":"first verified cohort"})
            else:
                cell[name] = item
        inputs.append(
            {
                "path": str(directory.resolve()),
                "condition": condition,
                "seed": seed,
                "bank": bank,
                "metadata_sha256": file_hash(path),
                "metrics_sha256": file_hash(directory / "metrics.npz"),
                "bank_parameter_roundoff_max_absolute": parameter_roundoff,
                "duplicate_score_roundoff": duplicate_roundoff,
            }
        )
    _require(bool(cells), "no selected complete evaluations")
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


def aggregate(
    directories,
    *,
    expected_seeds,
    expected_banks,
    draws=8192,
    bootstrap_seed=90871,
    conditions=None,
    require_oracle=False,
    policy_ids=None,
):
    """Summarize sPCE, gain over nominal and regret to the oracle on a complete condition/seed/bank grid.

    Args:
        directories
            Completed evaluation directories.
        expected_seeds
            Training seeds that must all be present.
        expected_banks
            Evaluation banks that must all be present.
        draws
            Number of bootstrap replicates.
        bootstrap_seed
            Random seed for the bootstrap.
        conditions
            Conditions to report, ``binary`` or ``control``; all by default.
        require_oracle
            Require an oracle at every non-control condition.
        policy_ids
            Policies to report, including ``nominal``; all by default.

    Returns:
        dict
            Per-policy rows with 95% intervals, per-cell means, inputs and bootstrap settings.
    """
    for label, values in (("training seeds", expected_seeds), ("evaluation banks", expected_banks)):
        _require(values and len(set(values)) == len(values), f"{label} must be nonempty and unique")
    _require(type(draws) is int and draws > 0, "bootstrap draws must be positive")
    _require(
        conditions is None
        or (conditions and set(conditions) <= {"binary", "control"} and len(set(conditions)) == len(conditions)),
        "conditions must be binary/control and unique",
    )
    cells, configuration, inputs = collect_evaluations(directories, conditions=conditions)
    if policy_ids is not None:
        _require(policy_ids and len(set(policy_ids)) == len(policy_ids), "policy_ids must be nonempty and unique")
        _require("nominal" in policy_ids, "policy selection requires nominal")
        control = "control"
        for key, cell in cells.items():
            selected = set(policy_ids) - ({"oracle"} if key[0] == control else set())
            _require(selected <= set(cell), f"requested policies missing in cell {key}: {selected-set(cell)}")
            cells[key] = {name: cell[name] for name in cell if name in selected}
    selected_conditions = sorted({key[0] for key in cells})
    if conditions is not None:
        _require(set(selected_conditions) == set(conditions), "requested condition has no evaluations")
    expected = {(b, s, e) for b in selected_conditions for s in expected_seeds for e in expected_banks}
    _require(
        set(cells) == expected,
        f"incomplete or extra condition/seed/bank grid: missing={expected-set(cells)}, extra={set(cells)-expected}",
    )
    control_condition = "control"
    cubes, orders, rows, cell_rows, alphas = {}, {}, [], [], {}
    robust_reference = None
    for condition in selected_conditions:
        first = cells[condition, expected_seeds[0], expected_banks[0]]
        ids = sorted(first, key=lambda name: (name != "nominal", name == "oracle", -first[name]["alpha"], name))
        robust = {name: item["alpha"] for name, item in first.items() if item["role"] == "robust"}
        _require(robust_reference is None or robust == robust_reference, "robust policy sets differ across conditions")
        robust_reference = robust
        if require_oracle and condition != control_condition:
            _require("oracle" in ids, f"missing oracle matched to condition {condition}")
        for s in expected_seeds:
            for bank in expected_banks:
                cell = cells[condition, s, bank]
                _require(set(cell) == set(ids), "policy sets differ across seeds/banks")
                _require(all(cell[name]["alpha"] == first[name]["alpha"] for name in ids), "policy alphas differ")
        # Axes: training seeds, independent banks, policies, paired trajectories.
        cubes[condition] = np.asarray(
            [
                [[cells[condition, s, bank][name]["scores"] for name in ids] for bank in expected_banks]
                for s in expected_seeds
            ]
        )
        orders[condition] = ids
        alphas[condition] = {name: first[name]["alpha"] for name in ids}
    for condition, cube in cubes.items():
        ids = orders[condition]
        baseline = cube[:, :, ids.index("nominal")]
        oracle = cube[:, :, ids.index("oracle")] if "oracle" in ids else None
        for i, name in enumerate(ids):
            scores = cube[:, :, i]
            gain = scores - baseline
            mean_ci, scope = _interval(scores, draws=draws, seed=bootstrap_seed)
            gain_ci, _ = _interval(gain, draws=draws, seed=bootstrap_seed)
            row = dict(
                condition=condition,
                policy_id=name,
                alpha=alphas[condition][name],
                spce_mean=float(scores.mean()),
                spce_interval_95=mean_ci,
                gain_nats=float(gain.mean()),
                gain_interval_95=gain_ci,
                per_seed_spce=scores.mean(axis=(1, 2)).tolist(),
                per_seed_gains=gain.mean(axis=(1, 2)).tolist(),
                positive_seed_count=int(np.sum(gain.mean(axis=(1, 2)) > 0)),
                interval_scope=scope,
                oracle_gap_nats=None,
                oracle_gap_recovery=None,
                regret_nats=None,
                regret_interval_95=None,
                gain_increase_over_control_nats=None,
                gain_increase_over_control_interval_95=None,
            )
            if oracle is not None:
                row["oracle_gap_nats"] = float((oracle - baseline).mean())
                row["oracle_gap_recovery"] = (
                    row["gain_nats"] / row["oracle_gap_nats"] if row["oracle_gap_nats"] > 0 else None
                )
                row["regret_nats"] = float((oracle - scores).mean())
                row["regret_interval_95"], _ = _interval(oracle - scores, draws=draws, seed=bootstrap_seed)
            if condition != control_condition and control_condition in cubes and name != "oracle":
                control = cubes[control_condition]
                control_ids = orders[control_condition]
                control_gain = control[:, :, control_ids.index(name)] - control[:, :, control_ids.index("nominal")]
                uplift = gain - control_gain
                row["gain_increase_over_control_nats"] = float(uplift.mean())
                row["gain_increase_over_control_interval_95"], _ = _interval(uplift, draws=draws, seed=bootstrap_seed)
            rows.append(row)
            for si, s in enumerate(expected_seeds):
                for bi, bank in enumerate(expected_banks):
                    cell_rows.append(
                        dict(
                            condition=condition,
                            training_seed=s,
                            evaluation_seed=bank,
                            policy_id=name,
                            alpha=alphas[condition][name],
                            spce_mean=float(scores[si, bi].mean()),
                        )
                    )
    return {
        "training_seeds": expected_seeds,
        "evaluation_seeds": expected_banks,
        "conditions": selected_conditions,
        "configuration": configuration,
        "rows": rows,
        "cells": cell_rows,
        "inputs": inputs,
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "information_note": "Finite-K true-model sPCE, not converged EIG. Regret is the gap to a learned true-model policy, not a certified optimum; negative gaps are retained.",
        "uncertainty_note": "Training seeds and banks receive equal weight. Crossed intervals resample their means; with one bank, uncertainty is conditional on that bank. Split names do not establish independence.",
    }


def write_report(result, output):
    """Write the summary as JSON, CSV and Markdown, then mark the report complete.

    Args:
        result
            Output of ``aggregate``.
        output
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
        "# CES binary-response comparison",
        "",
        result["information_note"],
        "",
        result["uncertainty_note"],
        "",
        "| Condition | Policy | Mean sPCE | Gain over nominal | Regret to learned oracle |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in result["rows"]:
        regret = "—" if row["regret_nats"] is None else f"{row['regret_nats']:.4f}"
        lines.append(
            f"| {row['condition']} | {row['policy_id']} | {row['spce_mean']:.4f} | {row['gain_nats']:+.4f} | {regret} |"
        )
    lines.extend(
        [
            "",
            "All values are in nats. See summary.csv for intervals and summary.json for individual training-seed results.",
        ]
    )
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    mark_complete(output, required=("summary.json", "summary.csv", "cells.csv", "RESULTS.md"))
    return output


def main(argv=None):
    """Aggregate saved evaluations into a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluation-dir", nargs="+", type=Path)
    source.add_argument("--results-root", type=Path, help="Campaign root containing evaluations/")
    parser.add_argument("--expected-seeds", type=int, nargs="+")
    parser.add_argument("--expected-banks", type=int, nargs="+")
    parser.add_argument(
        "--condition", action="append", choices=("binary", "control"), help="Select a condition (default: binary)"
    )
    parser.add_argument("--bootstrap-draws", type=int, default=8192)
    parser.add_argument("--bootstrap-seed", type=int, default=90871)
    parser.add_argument("--require-oracle", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    directories = args.evaluation_dir or sorted(
        {p.parent for p in (args.results_root / "evaluations").rglob("metrics.npz")}
    )
    seeds, banks = args.expected_seeds, args.expected_banks
    if len(directories) == 1 and (seeds is None or banks is None):
        path = directories[0] / "metadata.json"
        meta = json.loads((path if path.exists() else directories[0] / "summary.json").read_text())
        seeds = seeds or [meta["config"]["experiment"]["seed"]]
        banks = banks or [meta["evaluation_seed"]]
    if seeds is None or banks is None:
        parser.error("aggregate reports require --expected-seeds and --expected-banks")
    if args.output_dir.exists():
        raise FileExistsError(f"report output already exists: {args.output_dir}")
    result = aggregate(
        directories,
        expected_seeds=seeds,
        expected_banks=banks,
        draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
        conditions=args.condition or ["binary"],
        require_oracle=args.require_oracle,
    )
    write_report(result, args.output_dir)
    print(
        json.dumps(
            {"output_dir": str(args.output_dir), "conditions": result["conditions"], "rows": len(result["rows"])}
        )
    )
    return result


if __name__ == "__main__":
    main()
