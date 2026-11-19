"""Mean and lower-tail sPCE reports of the paper campaigns, recomputed from their frozen evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.cvar import analyze
from experiments.report import aggregate
from experiments.report import matched_scores
from experiments.report import write_report
from experiments.shared.artifacts import ARTIFACT_ROOT
from experiments.shared.study import STUDIES
from experiments.shared.study import load_study

SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
BANKS = [10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093]
OBJECTIVES = ("sibson", "arimoto")
# Each study's paper campaigns, merged into one; it also holds alphas outside the paper.
CAMPAIGNS = {"location_bias": "bias_neg2", "ces_contamination": "binary"}
REPORTS = ARTIFACT_ROOT / "paper" / "reports"
# Statistics of the submitted tables, whose mean sPCE the recomputed scores must reproduce.
MEAN_REFERENCE = ARTIFACT_ROOT / "paper" / "submitted_table_statistics.json"


def evaluation_inputs(study: str, objective: str) -> list[Path]:
    """Evaluations of one study and objective on the paper's training-seed by bank grid.

    Args:
        study: str
            ``location_bias`` or ``ces_contamination``.
        objective: str
            ``sibson`` or ``arimoto``.

    Returns:
        list[Path]
            One evaluation directory per training seed and bank.
    """
    if objective not in OBJECTIVES:
        raise ValueError("objective must be sibson or arimoto")
    root = ARTIFACT_ROOT / study / "campaigns" / CAMPAIGNS[study] / "evaluations" / objective
    return [root / f"seed_{seed}" / f"bank_{bank}" for seed in SEEDS for bank in BANKS]


def write_reports(study_name: str, objective: str, output: Path) -> None:
    """Write the mean and lower-tail reports of one study and objective.

    Args:
        study_name: str
            ``location_bias`` or ``ces_contamination``.
        objective: str
            ``sibson`` or ``arimoto``.
        output: Path
            New directory receiving ``mean/`` and ``cvar/``.
    """
    if output.exists():
        raise FileExistsError(output)
    study = load_study(study_name)
    matched = matched_scores(
        study,
        evaluation_inputs(study_name, objective),
        expected_seeds=SEEDS,
        expected_banks=BANKS,
    )
    if matched.configuration["objective"] != objective:
        raise ValueError(f"evaluations of {study_name} were not trained with {objective}")
    write_report(study, aggregate(study, matched), output / "mean")
    analyze(study, matched, output / "cvar", mean_reference=MEAN_REFERENCE)


def main(argv: list[str] | None = None) -> None:
    """Recompute the paper's reports of each study and objective."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORTS, help="receives <study>_<objective>/{mean,cvar}")
    parser.add_argument("--study", choices=STUDIES, action="append", help="study to report; both by default")
    parser.add_argument("--objective", choices=OBJECTIVES, action="append", help="objective to report; both by default")
    args = parser.parse_args(argv)
    for name in args.study or STUDIES:
        for objective in args.objective or OBJECTIVES:
            write_reports(name, objective, args.output_dir / f"{name}_{objective}")
            print(args.output_dir / f"{name}_{objective}", flush=True)


if __name__ == "__main__":
    main()
