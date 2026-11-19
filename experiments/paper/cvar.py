"""Reproduce the paper's lower-tail sPCE analyses from the frozen evaluation bundles."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.cvar import analyze
from experiments.paper.sources import BANKS
from experiments.paper.sources import CVAR_POLICIES
from experiments.paper.sources import OBJECTIVES
from experiments.paper.sources import SEEDS
from experiments.paper.sources import cvar_inputs
from experiments.shared.artifacts import ARTIFACT_ROOT
from experiments.shared.study import STUDIES
from experiments.shared.study import load_study

# Table statistics whose mean sPCE the reproduced score cubes must match.
MEAN_REFERENCE = ARTIFACT_ROOT / "paper_results" / "table_statistics.json"


def main(argv: list[str] | None = None) -> None:
    """Write one lower-tail analysis per paper study and objective."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="receives <study>_<objective>/ analyses")
    parser.add_argument("--study", choices=STUDIES, action="append", help="study to analyze; both by default")
    parser.add_argument("--objective", choices=OBJECTIVES, action="append", help="objective to analyze; both by default")
    args = parser.parse_args(argv)
    for name in args.study or STUDIES:
        for objective in args.objective or OBJECTIVES:
            analyze(
                load_study(name),
                cvar_inputs(name, objective),
                args.output_dir / f"{name}_{objective}",
                training_seeds=SEEDS,
                evaluation_seeds=BANKS,
                policy_ids=CVAR_POLICIES,
                mean_reference=MEAN_REFERENCE,
            )


if __name__ == "__main__":
    main()
