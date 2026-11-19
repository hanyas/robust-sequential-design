"""Lower-tail sPCE of saved matched evaluations with crossed-bootstrap intervals; no new rollouts."""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np

from experiments import report
from experiments.shared.artifacts import REPOSITORY_ROOT
from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import crossed_bootstrap_lower_tail
from experiments.shared.statistics import crossed_bootstrap_means
from experiments.shared.study import STUDIES
from experiments.shared.study import Study
from experiments.shared.study import load_study
from experiments.shared.study import study_name

TAIL_FRACTIONS = [0.05, 0.10, 0.20]
PRIMARY_TAIL = 1


def interval(values: np.ndarray) -> list:
    """Pointwise 95% percentile interval along the first axis.

    Args:
        values: np.ndarray
            Bootstrap draws.

    Returns:
        list
            The 2.5% and 97.5% quantiles.
    """
    return np.quantile(values, [0.025, 0.975], axis=0).tolist()


def label(policy_id: str, objective: str) -> str:
    """Display label of a policy: ``Nominal``, ``Oracle``, or the objective and alpha."""
    if policy_id in ("nominal", "oracle"):
        return policy_id.capitalize()
    return f"{objective.capitalize()}, alpha={policy_id.removeprefix('robust_').replace('p', '.')}"


def _check_mean_reference(path, study, objective, policy_ids, scores):
    """Check that the saved scores reproduce the mean sPCE of reference table statistics."""
    reference = json.loads(path.read_text())
    for policy_id, values in zip(policy_ids, scores, strict=True):
        row = next(
            r
            for r in reference["rows"]
            if r["benchmark"] == study.BENCHMARK and r["objective"] == objective and r["policy_id"] == policy_id
        )
        np.testing.assert_allclose(values.mean(), row["spce_mean"], rtol=0, atol=1e-12)
    return {"path": str(path.resolve()), "sha256": file_hash(path), "mean_agreement_atol": 1e-12}


def _write_results(output, study, plan, rows, draws):
    """Write the Markdown summary of the lower-tail analysis."""

    def fmt(value, bounds):
        return f"{value:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]"

    objective, seeds = plan["objective"], len(plan["training_seeds"])
    pooled = len(plan["evaluation_seeds"]) * plan["num_trajectories_per_cell"]
    condition = study.CONDITION_KEY
    lines = [
        f"# {objective.capitalize()} {plan['study']}: lower-tail sPCE",
        "",
        f"{seeds} training seeds, {len(plan['evaluation_seeds'])} shared evaluation banks, "
        f"{plan['num_trajectories_per_cell']:,} trajectories per cell; {condition} {plan[condition]}. "
        "Higher scores and positive differences are better. Brackets are pointwise paired 95% crossed-bootstrap intervals.",
        "",
        f"CVaR pools {pooled:,} scores within each trained policy before averaging its lower tail, then averages over "
        f"training seeds. Tail membership is recomputed in all {draws:,} bootstrap resamples. Alpha selection is exploratory.",
        "",
        "## Primary result: lowest 10%",
        "",
        "| Policy | Mean sPCE | Lower-tail CVaR (10%) | CVaR gain over nominal | Positive training seeds |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        tail = row["tails"][PRIMARY_TAIL]
        nominal = row["policy_id"] == "nominal"
        gain = "—" if nominal else fmt(tail["gain_over_nominal_nats"], tail["gain_interval_95"])
        positive = "—" if nominal else f"{tail['positive_training_seeds']}/{seeds}"
        lines.append(
            f"| {label(row['policy_id'], objective)} | {fmt(row['mean_spce_nats'], row['mean_interval_95'])} "
            f"| {fmt(tail['cvar_nats'], tail['cvar_interval_95'])} | {gain} | {positive} |"
        )
    lines += [
        "",
        "## Tail-fraction sensitivity: gain over nominal",
        "",
        "| Policy | Lowest 5% | Lowest 10% | Lowest 20% |",
        "|---|---:|---:|---:|",
    ]
    for row in rows[1:]:
        cells = " | ".join(fmt(t["gain_over_nominal_nats"], t["gain_interval_95"]) for t in row["tails"])
        lines.append(f"| {label(row['policy_id'], objective)} | {cells} |")
    lines += [
        "",
        "The tails are selected separately for each policy. Reported differences subtract policy CVaRs; they are not "
        "the CVaR of paired trajectory differences. Negative sPCE values are retained. The oracle is a learned "
        "true-model policy, not a certified tail-optimal policy.",
        "",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines))


def analyze(
    study: Study,
    directories,
    output: Path | str,
    *,
    training_seeds: list[int],
    evaluation_seeds: list[int],
    policy_ids: list[str] | None = None,
    mean_reference: Path | str | None = None,
    draws: int = 8192,
    bootstrap_seed: int = 90871,
) -> list[dict]:
    """Compute lower-tail CVaR and mean sPCE with crossed-bootstrap intervals, and write the analysis.

    Args:
        study: Study
            Study hooks.
        directories
            Completed evaluation directories of one deployment condition and objective.
        output: Path | str
            New analysis directory.
        training_seeds: list[int]
            Training seeds that must all be present.
        evaluation_seeds: list[int]
            Evaluation banks that must all be present.
        policy_ids: list[str] | None
            Policies to analyze, including ``nominal``; all by default.
        mean_reference: Path | str | None
            Optional table statistics whose mean sPCE the saved scores must reproduce.
        draws: int
            Number of bootstrap replicates.
        bootstrap_seed: int
            Random seed for the bootstrap.

    Returns:
        list[dict]
            Per-policy summary rows.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    directories = list(directories)
    print(f"Validating {len(directories)} saved evaluation bundles", flush=True)
    matched = report.matched_scores(
        study, directories, expected_seeds=training_seeds, expected_banks=evaluation_seeds, policy_ids=policy_ids
    )
    configuration, ids = matched.configuration, matched.policy_ids
    objective = configuration["objective"]
    # Axes: policies, training seeds, banks, trajectories; contiguous so that means sum in a fixed order.
    scores = np.ascontiguousarray(np.moveaxis(matched.scores, 2, 0))
    reference_record = None
    if mean_reference is not None:
        reference_record = _check_mean_reference(Path(mean_reference), study, objective, ids, scores)
    plan = {
        "study": study_name(study),
        "objective": objective,
        study.CONDITION_KEY: matched.condition,
        "training_seeds": training_seeds,
        "evaluation_seeds": evaluation_seeds,
        "policy_ids": ids,
        "tail_fractions": TAIL_FRACTIONS,
        "primary_tail_fraction": TAIL_FRACTIONS[PRIMARY_TAIL],
        "num_trajectories_per_cell": configuration["num_trajectories"],
        "num_spce_samples": configuration["num_spce_samples"],
        "horizon": configuration["training"]["num_time_steps"],
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "estimand": "For each trained policy, pool all evaluation banks and average the lowest tail fraction of "
        "trajectory sPCE scores; then average equally across training seeds.",
        "intervals": "Pointwise 95% percentile crossed bootstrap over training seeds and shared evaluation banks; "
        "pooled tail membership is recomputed within every resample. The same resampling indices pair all "
        "policies and tail levels.",
        "scope": "True-model finite-contrast sPCE on saved deployment trajectories. No new likelihood evaluations "
        "or simulations.",
        "selection": "Exploratory alpha sweep; intervals are not adjusted for selecting alpha or for multiple comparisons.",
    }
    output.mkdir(parents=True)
    write_json(output / "plan.json", plan)
    np.savez_compressed(
        output / "pointwise_scores.npz",
        spce_utilities=scores,
        policy_id=ids,
        training_seeds=training_seeds,
        evaluation_seeds=evaluation_seeds,
    )
    write_json(
        output / "inputs.json",
        {"configuration": configuration, "cohorts": matched.inputs, "mean_reference": reference_record},
    )
    # Snapshot the analysis sources; the compact score cube permits recomputation without the trajectory bundles.
    modules = (__file__, report.__file__, inspect.getfile(crossed_bootstrap_means), inspect.getfile(load_study), study.__file__)
    sources = [Path(module).resolve().relative_to(REPOSITORY_ROOT) for module in modules]
    for path in sources:
        (output / "analysis_source" / path).parent.mkdir(parents=True, exist_ok=True)
        (output / "analysis_source" / path).write_bytes((REPOSITORY_ROOT / path).read_bytes())
    write_json(output / "source_checksums.json", {str(path): file_hash(REPOSITORY_ROOT / path) for path in sources})
    estimates, per_seed, tail_draws, mean_draws = [], [], [], []
    start = time.monotonic()
    for policy_id, values in zip(ids, scores, strict=True):
        result = crossed_bootstrap_lower_tail(values, TAIL_FRACTIONS, num_draws=draws, seed=bootstrap_seed)
        estimates.append(result["estimate"])
        per_seed.append(result["per_training_seed"])
        tail_draws.append(result["joint"])
        mean_draws.append(crossed_bootstrap_means(values.mean(axis=2), num_draws=draws, seed=bootstrap_seed)["joint"])
        progress = {
            "policy": policy_id,
            "mean_spce": float(values.mean()),
            "cvar": result["estimate"].tolist(),
            "elapsed_seconds": time.monotonic() - start,
        }
        print(json.dumps(progress), flush=True)
    estimates, per_seed, tail_draws, mean_draws = map(np.asarray, (estimates, per_seed, tail_draws, mean_draws))
    np.savez_compressed(
        output / "bootstrap.npz",
        tail_draws=tail_draws,
        mean_draws=mean_draws,
        policy_id=ids,
        tail_fractions=TAIL_FRACTIONS,
        per_training_seed_cvar=per_seed,
    )
    rows = []
    for i, (policy_id, alpha) in enumerate(zip(ids, matched.alphas, strict=True)):
        tails = []
        for j, fraction in enumerate(TAIL_FRACTIONS):
            tails.append(
                {
                    "tail_fraction": fraction,
                    "cvar_nats": float(estimates[i, j]),
                    "cvar_interval_95": interval(tail_draws[i, :, j]),
                    "gain_over_nominal_nats": float(estimates[i, j] - estimates[0, j]),
                    "gain_interval_95": interval(tail_draws[i, :, j] - tail_draws[0, :, j]),
                    "per_training_seed_cvar": per_seed[i, :, j].tolist(),
                    "per_training_seed_gains": (per_seed[i, :, j] - per_seed[0, :, j]).tolist(),
                    "positive_training_seeds": int(np.sum(per_seed[i, :, j] > per_seed[0, :, j])),
                }
            )
        rows.append(
            {
                "policy_id": policy_id,
                "alpha": alpha,
                "mean_spce_nats": float(scores[i].mean()),
                "mean_interval_95": interval(mean_draws[i]),
                "mean_gain_nats": float(scores[i].mean() - scores[0].mean()),
                "mean_gain_interval_95": interval(mean_draws[i] - mean_draws[0]),
                "per_training_seed_mean_spce": scores[i].mean(axis=(1, 2)).tolist(),
                "tails": tails,
            }
        )
    write_json(
        output / "summary.json",
        {"plan": plan, "rows": rows, "source_count": len(matched.inputs), "mean_reference": reference_record},
    )
    _write_results(output, study, plan, rows, draws)
    required = (
        "plan.json",
        "inputs.json",
        "pointwise_scores.npz",
        "bootstrap.npz",
        "summary.json",
        "RESULTS.md",
        "source_checksums.json",
        *[f"analysis_source/{path}" for path in sources],
    )
    mark_complete(output, required=required)
    print(output / "RESULTS.md", flush=True)
    return rows


def main(argv: list[str] | None = None) -> list[dict]:
    """Write the lower-tail analysis of one study's saved evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--evaluation-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--expected-banks", type=int, nargs="+", required=True)
    parser.add_argument("--policy-id", action="append", help="policy to analyze, including nominal; all by default")
    parser.add_argument("--mean-reference", type=Path, help="table statistics whose mean sPCE must be reproduced")
    parser.add_argument("--bootstrap-draws", type=int, default=8192)
    parser.add_argument("--bootstrap-seed", type=int, default=90871)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return analyze(
        load_study(args.study),
        args.evaluation_dir,
        args.output_dir,
        training_seeds=args.expected_seeds,
        evaluation_seeds=args.expected_banks,
        policy_ids=args.policy_id,
        mean_reference=args.mean_reference,
        draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
    )


if __name__ == "__main__":
    main()
