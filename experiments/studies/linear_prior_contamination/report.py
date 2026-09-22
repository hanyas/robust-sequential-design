"""Prior-contamination summaries from saved pointwise scores."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import bootstrap_indices
from experiments.shared.statistics import paired_mean_summary
from robayesed.evaluation import regret_gap_fraction


def _bootstrap_summary(
    *,
    spce: np.ndarray,
    report_gains: np.ndarray | None,
    num_draws: int,
    seed: int,
) -> list[dict[str, float | None]]:
    """Summarize both metrics with one matched resampling plan."""
    num_policies, num_trajectories = spce.shape
    if report_gains is not None and report_gains.shape != (num_policies - 2, num_trajectories):
        raise ValueError("report gains and sPCE arrays have incompatible shapes")
    if num_draws <= 0:
        raise ValueError("bootstrap draw count must be positive")

    report_estimates = (
        np.zeros(num_policies - 2)
        if report_gains is None
        else np.asarray(np.mean(report_gains, axis=1, dtype=np.float64))
    )
    eig_estimates = np.asarray(
        [regret_gap_fraction(spce[index], spce[0], spce[-1]) for index in range(1, num_policies - 1)],
        dtype=np.float64,
    )
    report_bootstrap = np.empty((num_policies - 2, num_draws), dtype=np.float64)
    eig_bootstrap = np.empty_like(report_bootstrap)
    oracle_gap_bootstrap = np.empty(num_draws, dtype=np.float64)
    for start, stop, indices in bootstrap_indices(num_trajectories, num_draws, seed, compact=True):
        if report_gains is not None:
            report_bootstrap[:, start:stop] = np.mean(
                report_gains[:, indices],
                axis=2,
                dtype=np.float64,
            )
        nominal_means = np.mean(spce[0][indices], axis=1, dtype=np.float64)
        oracle_means = np.mean(spce[-1][indices], axis=1, dtype=np.float64)
        denominator = oracle_means - nominal_means
        oracle_gap_bootstrap[start:stop] = denominator
        for robust_index, policy_index in enumerate(range(1, num_policies - 1)):
            policy_means = np.mean(spce[policy_index][indices], axis=1, dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = (policy_means - nominal_means) / denominator
            eig_bootstrap[robust_index, start:stop] = np.where(denominator > 0.0, ratios, np.nan)

    rows = []
    stable_oracle_gap = np.quantile(oracle_gap_bootstrap, 0.025) > 0.0
    for index in range(num_policies - 2):
        finite_eig = eig_bootstrap[index][np.isfinite(eig_bootstrap[index])]
        report_eig_interval = stable_oracle_gap and finite_eig.size > 0
        rows.append(
            {
                **(
                    {
                        "log_report_gain": float(report_estimates[index]),
                        "log_report_gain_ci95_lower": float(np.quantile(report_bootstrap[index], 0.025)),
                        "log_report_gain_ci95_upper": float(np.quantile(report_bootstrap[index], 0.975)),
                    }
                    if report_gains is not None
                    else {}
                ),
                "eig_gap_recovered": (float(eig_estimates[index]) if np.isfinite(eig_estimates[index]) else None),
                "eig_gap_recovered_ci95_lower": (
                    float(np.quantile(finite_eig, 0.025)) if report_eig_interval else None
                ),
                "eig_gap_recovered_ci95_upper": (
                    float(np.quantile(finite_eig, 0.975)) if report_eig_interval else None
                ),
            }
        )
    return rows


def build_summary_rows(
    *,
    weights: tuple[float, ...],
    alphas: tuple[float, ...],
    spce_estimates: np.ndarray,
    log_report_gains: np.ndarray | None,
    num_bootstrap_draws: int,
    bootstrap_seed: int,
    report_orders: tuple[float, ...] | None = None,
) -> list[dict[str, Any]]:
    """Join policy regret and report-score estimates by alpha, with independent order sets."""
    report_orders = alphas[1:] if report_orders is None else report_orders
    if spce_estimates.ndim != 3 or spce_estimates.shape[:2] != (len(weights), len(alphas) + 1):
        raise ValueError("sPCE scores disagree with the scenario and policy axes")
    if log_report_gains is not None and log_report_gains.shape != (
        len(weights),
        len(report_orders),
        spce_estimates.shape[2],
    ):
        raise ValueError("report gains disagree with the independent report-order axis")
    rows = []
    for index, scenario in enumerate(weights):
        seed = bootstrap_seed + index
        summaries = _bootstrap_summary(
            spce=np.asarray(spce_estimates[index], dtype=np.float64),
            report_gains=None,
            num_draws=num_bootstrap_draws,
            seed=seed,
        )
        report_summaries = (
            {}
            if log_report_gains is None
            else dict(
                zip(
                    report_orders,
                    paired_mean_summary(
                        log_report_gains[index], num_draws=num_bootstrap_draws, seed=seed, compact=True
                    ),
                    strict=True,
                )
            )
        )
        policy_summaries = dict(zip(alphas[1:], summaries, strict=True))
        orders = tuple(dict.fromkeys((*alphas[1:], *report_summaries)))
        metric_names = tuple(summaries[0]) if summaries else ()
        for alpha in orders:
            summary = policy_summaries.get(alpha, dict.fromkeys(metric_names))
            report = report_summaries.get(alpha)
            report_fields = {
                "log_report_gain": None if report is None else report["mean"],
                "log_report_gain_ci95_lower": None if report is None else report["lower"],
                "log_report_gain_ci95_upper": None if report is None else report["upper"],
            }
            rows.append(
                {
                    "mixture_weight": scenario,
                    "alpha": alpha,
                    **(report_fields if log_report_gains is not None else {}),
                    **summary,
                }
            )
    return rows


def build_log_score_rows(
    *,
    weights: tuple[float, ...],
    alphas: tuple[float, ...],
    report_policies: list[dict[str, Any]],
    spce_estimates: np.ndarray,
    log_scores: np.ndarray,
    training_seed: int,
    num_bootstrap_draws: int,
    bootstrap_seed: int,
    include_random: bool = False,
) -> list[dict[str, Any]]:
    """Summarize robust log scores and EIG gaps, including the uniform baseline."""
    num_policies = len(alphas) + 1 + int(include_random)
    if spce_estimates.ndim != 3 or spce_estimates.shape[:2] != (len(weights), num_policies):
        raise ValueError("sPCE scores disagree with the scenario and policy axes")
    if tuple(policy["alpha"] for policy in report_policies) != alphas[1:]:
        raise ValueError("reporting alphas must match the trained robust policies")
    if log_scores.shape != (len(weights), len(report_policies), spce_estimates.shape[2]):
        raise ValueError("log scores disagree with the scenario and robust policy axes")
    rows = []
    for index, weight in enumerate(weights):
        gaps = _bootstrap_summary(
            spce=np.asarray(spce_estimates[index], dtype=np.float64),
            report_gains=None,
            num_draws=num_bootstrap_draws,
            seed=bootstrap_seed,
        )
        scores = paired_mean_summary(
            log_scores[index], num_draws=num_bootstrap_draws, seed=bootstrap_seed, compact=True
        )
        robust_gaps = gaps[:-1] if include_random else gaps
        for policy, gap, score in zip(report_policies, robust_gaps, scores, strict=True):
            rows.append(
                {
                    "seed": training_seed,
                    "mixture_weight": weight,
                    **policy,
                    "expected_log_score": score["mean"],
                    "expected_log_score_ci95_lower": score["lower"],
                    "expected_log_score_ci95_upper": score["upper"],
                    **gap,
                }
            )
        if include_random:
            rows.append(
                {
                    "seed": training_seed,
                    "mixture_weight": weight,
                    "policy_id": "random_uniform",
                    "alpha": None,
                    "objective": None,
                    "expected_log_score": None,
                    "expected_log_score_ci95_lower": None,
                    "expected_log_score_ci95_upper": None,
                    **gaps[-1],
                }
            )
    return rows


def _csv_text(rows: list[dict[str, Any]]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _format_interval(row: dict[str, Any], metric: str, *, percentage: bool = False) -> str:
    estimate = row[metric]
    lower = row[f"{metric}_ci95_lower"]
    upper = row[f"{metric}_ci95_upper"]
    if estimate is None:
        return "NA"
    scale = 100.0 if percentage else 1.0
    suffix = "%" if percentage else ""
    if lower is None or upper is None:
        return f"{scale * estimate:+.2f}{suffix} [CI unavailable]"
    return f"{scale * estimate:+.2f}{suffix} [{scale * lower:+.2f}, {scale * upper:+.2f}]"


def _markdown_text(rows: list[dict[str, Any]]) -> str:
    absolute_scores = "expected_log_score" in rows[0]
    score_metric = "expected_log_score" if absolute_scores else "log_report_gain"
    policy_columns = "mixture s | policy | objective | alpha" if absolute_scores else "mixture s | alpha"
    separator = "|---:|---|---|---:|---:|" if absolute_scores else "|---:|---:|---:|"
    labels = []
    for row in rows:
        alpha = f"{row['alpha']:g}" if row["alpha"] is not None else "-"
        labels.append(
            f"| {row['mixture_weight']:g} | "
            + (f"{row['policy_id']} | {row['objective'] or '-'} | " if absolute_scores else "")
            + f"{alpha} | "
        )
    lines = [
        "# Alpha-regret evaluation",
        "",
        "All intervals are matched-trajectory bootstrap 95% intervals, conditional on the shared sPCE contrast bank.",
        "",
        (
            "## Expected log score under the true DGP"
            if absolute_scores
            else "## Log-report gain on oracle-policy trajectories"
        ),
        "",
        (
            r"Entries are $E_q[\log r_{o,\alpha}(\theta^*\mid\tau^{\pi})]$ in nats, using each robust policy's trained objective and alpha; higher is better."
            if absolute_scores
            else r"Entries are $E[\log r_\alpha(\theta^*\mid\tau)-\log r_1(\theta^*\mid\tau)]$ in nats; higher is better."
        ),
        "",
        f"| {policy_columns} | {'expected log score' if absolute_scores else 'log-report gain'} |",
        separator,
    ]
    for row, label in zip(rows, labels, strict=True):
        if absolute_scores and row["policy_id"] == "random_uniform":
            continue
        lines.append(f"{label}{_format_interval(row, score_metric)} |")
    lines.extend(
        [
            "",
            "## Oracle--nominal EIG gap recovered",
            "",
            (
                r"Entries are $(I_q(\pi)-I_q(\pi_1))/(I_q(\pi_s^*)-I_q(\pi_1))$ for each robust or uniform-random policy; higher is better."
                if absolute_scores
                else r"Entries are $(I_q(\pi_\alpha)-I_q(\pi_1))/(I_q(\pi_s^*)-I_q(\pi_1))$; higher is better."
            ),
            "The quantity is undefined at s=0 because the oracle and nominal policies coincide.",
            "Its interval is also reported as NA if the bootstrap cannot establish a positive oracle--nominal gap.",
            "",
            f"| {policy_columns} | EIG gap recovered |",
            separator,
        ]
    )
    for row, label in zip(rows, labels, strict=True):
        lines.append(f"{label}{_format_interval(row, 'eig_gap_recovered', percentage=True)} |")
    return "\n".join(lines) + "\n"


def report(evaluation_dir: Path, output_dir: Path, *, bootstrap_draws: int | None = None) -> Path:
    """Recompute summaries from saved pointwise scores, without simulation."""
    if not (evaluation_dir / "_SUCCESS").is_file():
        raise ValueError(f"incomplete evaluation: {evaluation_dir}")
    verify_checksums(evaluation_dir)
    metadata_path = evaluation_dir / "metadata.json"
    if not metadata_path.exists():
        metadata_path = evaluation_dir / "summary.json"
    metadata = json.loads(metadata_path.read_text())
    draws = bootstrap_draws if bootstrap_draws is not None else metadata["num_bootstrap_draws"]
    with np.load(evaluation_dir / "metrics.npz", allow_pickle=False) as arrays:
        if "log_scores" in arrays:
            rows = build_log_score_rows(
                weights=tuple(map(float, arrays["mixture_weights"])),
                alphas=tuple(metadata["alphas"]),
                report_policies=metadata["report_policies"],
                spce_estimates=arrays["spce_utilities"],
                log_scores=arrays["log_scores"],
                training_seed=metadata["seed"],
                num_bootstrap_draws=draws,
                bootstrap_seed=metadata["evaluation_seed"],
                include_random="random_uniform" in arrays["policy_ids"],
            )
        else:
            orders = (
                tuple(map(float, arrays["report_alphas"]))
                if "report_alphas" in arrays
                else tuple(metadata["alphas"][1:])
            )
            rows = build_summary_rows(
                weights=tuple(map(float, arrays["mixture_weights"])),
                alphas=tuple(metadata["alphas"]),
                spce_estimates=arrays["spce_utilities"],
                log_report_gains=arrays["log_report_gains"] if "log_report_gains" in arrays else None,
                report_orders=orders,
                num_bootstrap_draws=draws,
                bootstrap_seed=metadata["evaluation_seed"],
            )
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        output_dir / "summary.json",
        {
            **metadata,
            "rows": rows,
            "num_bootstrap_draws": draws,
            "report_input": {
                "path": str(evaluation_dir.resolve()),
                "scores_sha256": file_hash(evaluation_dir / "metrics.npz"),
            },
        },
    )
    (output_dir / "summary.csv").write_text(_csv_text(rows))
    (output_dir / "summary.md").write_text(_markdown_text(rows))
    mark_complete(output_dir, required=("summary.json", "summary.csv", "summary.md"))
    return output_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int)
    args = parser.parse_args(argv)
    return report(args.evaluation_dir, args.output_dir, bootstrap_draws=args.bootstrap_draws)


if __name__ == "__main__":
    main()
