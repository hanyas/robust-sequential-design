"""Audit matched policy evaluations and distinguish simulation from training variation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import crossed_bootstrap_means


def summarize(values: np.ndarray, settings: dict) -> dict:
    """Describe a paired score matrix with conditional and joint intervals."""
    draws = crossed_bootstrap_means(values, num_draws=settings["bootstrap_draws"], seed=settings["bootstrap_seed"])
    return {
        "mean": float(values.mean()),
        "ci95": {axis: np.quantile(v, [0.025, 0.975]).tolist() for axis, v in draws.items()},
        "evaluation_standard_error": float(values.mean(axis=0).std(ddof=1) / np.sqrt(values.shape[1])),
        "training_standard_error": float(values.mean(axis=1).std(ddof=1) / np.sqrt(values.shape[0])),
        "per_training_seed": values.mean(axis=1).tolist(),
        "per_evaluation_seed": values.mean(axis=0).tolist(),
    }


def load_case(root: Path, case: dict, settings: dict, mode: str) -> dict[str, np.ndarray]:
    """Verify actor identities, matched banks and saved pointwise scores."""
    directory = root / case["reference" if mode == "deterministic" else "output"]
    seeds, evaluations = settings["training_seeds"], settings["evaluation_seeds"]
    matrices = {
        name: np.empty((len(seeds), len(evaluations)))
        for name in (
            "spce",
            "positive_gain_spce",
            "negative_gain_spce",
            "negative_gain_design_squared",
        )
    }
    if mode == "stochastic":
        matrices["spce_lower_k"] = np.empty_like(matrices["spce"])
    for i, seed in enumerate(seeds):
        actor = case["policies"][str(seed)]
        bundle = root / actor["directory"]
        if file_hash(bundle / "policy.pkl") != actor["sha256"]:
            raise ValueError(f"actor changed: {bundle}")
        config = json.loads((bundle / "results.json").read_text())["config"]
        for key, expected in {
            "seed": seed,
            "objective": case["objective"],
            "alpha": case["alpha"],
            "method": case["role"],
        }.items():
            if config.get(key) != expected:
                raise ValueError(f"training configuration mismatch: {bundle}/{key}")
        for j, evaluation_seed in enumerate(evaluations):
            cell = directory / f"cells/train-{seed}/eval-{evaluation_seed}"
            if not (cell / "_SUCCESS").is_file():
                raise FileNotFoundError(f"incomplete evaluation: {cell}")
            verify_checksums(cell)
            metadata = json.loads((cell / "metadata.json").read_text())
            expected = {
                "training_seed": seed,
                "evaluation_seed": evaluation_seed,
                "policy_sha256": actor["sha256"],
                "num_time_steps": settings["evaluation_horizon"],
                "num_spce_samples": settings["num_spce_samples"],
                "num_trajectories": settings["num_trajectories"],
                "stochastic": mode == "stochastic",
                "contamination_weight": case["weight"],
                "slew_rate": 0.0,
                "entropy_bonus": 0.0,
                "contamination_mean": settings["scenarios"][case["scenario"]]["contamination_mean"],
                "contamination_std": settings["scenarios"][case["scenario"]]["contamination_std"],
            }
            expected.update(settings["banks"][str(case["weight"])][str(evaluation_seed)])
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise ValueError(f"evaluation mismatch: {cell}/{key}")
            with np.load(cell / "metrics.npz") as saved:
                scores = saved["spce"]
                negative_gain = saved["true_parameters"][:, 2] < 0.0
                if not np.isfinite(scores).all() or not negative_gain.any() or negative_gain.all():
                    raise ValueError(f"invalid score or parameter bank: {cell}")
                matrices["spce"][i, j] = scores.mean()
                matrices["positive_gain_spce"][i, j] = scores[~negative_gain].mean()
                matrices["negative_gain_spce"][i, j] = scores[negative_gain].mean()
                matrices["negative_gain_design_squared"][i, j] = np.square(saved["designs"][negative_gain]).mean()
                if mode == "stochastic":
                    matrices["spce_lower_k"][i, j] = saved["spce_lower_k"].mean()
            if not np.isclose(matrices["spce"][i, j], metadata["mean_spce"], rtol=0, atol=1e-10):
                raise ValueError(f"summary mismatch: {cell}")
    return matrices


def diagnose(campaign: Path, *, modes: tuple[str, ...]) -> dict:
    """Report absolute paired effects before relative gap-recovery estimates."""
    settings = json.loads((campaign / "campaign.json").read_text())
    root = campaign.parents[2]
    grids = {mode: {} for mode in modes}
    for mode in modes:
        for case in settings["cases"]:
            grids[mode].setdefault(str(case["weight"]), {})[case["name"]] = load_case(root, case, settings, mode)
            print(f"Verified {mode} {case['id']}", flush=True)
    output = {
        "settings": {
            key: settings[key]
            for key in (
                "training_seeds",
                "evaluation_seeds",
                "evaluation_horizon",
                "num_trajectories",
                "num_spce_samples",
                "lower_num_spce_samples",
                "bootstrap_draws",
                "bootstrap_seed",
            )
        },
        "interpretation": {
            "evaluation": "Resample shared simulation-bank columns; conditional on these saved actors.",
            "training": "Resample training-seed rows; conditional on these evaluation banks.",
            "joint": "Resample both axes; same indices for all paired policies and modes.",
            "variance": "Conditional intervals are sensitivity analyses, not an additive variance decomposition.",
            "components": "Subsets by the sign of the true control gain; scored against the full mixture DGP.",
            "contrast_sensitivity": "Nested lower-K versus main-K scores on the same stochastic paths; not a bound on remaining sPCE bias.",
            "selection": "All ten trained actors; no exclusions, smoothing across alpha, or checkpoint selection.",
        },
        "results": {},
        "execution_mode_comparisons": {},
    }
    lines = [
        "# Matched evaluation diagnostic",
        "",
        "All effects are in nats. Primary means retain the original mixture sampling and sPCE estimator.",
        "",
        "| Mode | Weight | Policy | Oracle − nominal | Oracle − policy | Policy − nominal | Evaluation-only 95% CI | Joint 95% CI | Recovery |",
        "|---|---:|---|---:|---:|---:|---|---|---:|",
    ]
    for mode, weights in grids.items():
        output["results"][mode] = {}
        for weight, policies in weights.items():
            nominal, oracle = policies["nominal"]["spce"], policies["oracle"]["spce"]
            gap = oracle - nominal
            gap_draws = crossed_bootstrap_means(
                gap, num_draws=settings["bootstrap_draws"], seed=settings["bootstrap_seed"]
            )["joint"]
            stable_gap = np.quantile(gap_draws, 0.025) > 0.0
            results = {"oracle_minus_nominal": summarize(gap, settings), "policies": {}}
            for name, matrices in policies.items():
                scores = matrices["spce"]
                gain = summarize(scores - nominal, settings)
                item = {
                    "spce": summarize(scores, settings),
                    "gain_vs_nominal": gain,
                    "oracle_minus_policy": summarize(oracle - scores, settings),
                    "positive_gain_spce": summarize(matrices["positive_gain_spce"], settings),
                    "negative_gain_spce": summarize(matrices["negative_gain_spce"], settings),
                    "negative_gain_design_squared": summarize(matrices["negative_gain_design_squared"], settings),
                    "recovery": float((scores - nominal).mean() / gap.mean()) if gap.mean() > 0 else None,
                    "recovery_ci95": None,
                }
                if stable_gap:
                    gain_draws = crossed_bootstrap_means(
                        scores - nominal, num_draws=settings["bootstrap_draws"], seed=settings["bootstrap_seed"]
                    )["joint"]
                    item["recovery_ci95"] = np.quantile(gain_draws / gap_draws, [0.025, 0.975]).tolist()
                if mode == "stochastic":
                    change = scores - matrices["spce_lower_k"]
                    item["k_score_change"] = summarize(change, settings)
                    item["k_gain_change"] = summarize(
                        change - (nominal - policies["nominal"]["spce_lower_k"]), settings
                    )
                results["policies"][name] = item
                if name not in ("nominal", "oracle"):
                    interval = lambda values: f"[{values[0]:+.4f}, {values[1]:+.4f}]"
                    recovery = f"{100 * item['recovery']:.2f}%" if item["recovery"] is not None else "undefined"
                    lines.append(
                        f"| {mode} | {weight} | {name} | {gap.mean():.4f} | {(oracle-scores).mean():.4f} | {gain['mean']:+.4f} | {interval(gain['ci95']['evaluation'])} | {interval(gain['ci95']['joint'])} | {recovery} |"
                    )
            middle = policies["sibson-alpha-0.85"]["spce"]
            neighbors = (policies["sibson-alpha-0.9"]["spce"] + policies["sibson-alpha-0.8"]["spce"]) / 2
            results["alpha_085_minus_neighbor_average"] = summarize(middle - neighbors, settings)
            output["results"][mode][weight] = results
    if set(modes) == {"deterministic", "stochastic"}:
        for weight, policies in grids["stochastic"].items():
            reference = grids["deterministic"][weight]
            nominal_change = policies["nominal"]["spce"] - reference["nominal"]["spce"]
            output["execution_mode_comparisons"][weight] = {
                name: {
                    "stochastic_minus_deterministic": summarize(p["spce"] - reference[name]["spce"], settings),
                    "gain_change": summarize(p["spce"] - reference[name]["spce"] - nominal_change, settings),
                }
                for name, p in policies.items()
            }
    suffix = "-".join(modes)
    write_json(campaign / f"analysis-{suffix}.json", output)
    (campaign / f"analysis-{suffix}.md").write_text("\n".join(lines) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=("deterministic", "stochastic"), default=["deterministic", "stochastic"]
    )
    args = parser.parse_args()
    diagnose(args.campaign.resolve(), modes=tuple(args.modes))


if __name__ == "__main__":
    main()
