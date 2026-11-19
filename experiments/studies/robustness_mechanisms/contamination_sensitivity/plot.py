"""Render Figure 1 from its current paper styles and six CSV tables."""

import argparse
from pathlib import Path

from experiments.studies.robustness_mechanisms.render import ARTIFACT_ROOT, render_tikz
from .model import calculate


def run(output, recompute=False):
    if recompute or not all(
        (output / f"{name}_{kind}.csv").exists()
        for name in ("location", "variance")
        for kind in ("density", "value", "report")
    ):
        calculate(output)
    render_tikz(output, "contamination_sensitivity", Path(__file__).parent, ["location_row", "variance_row"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "contamination_sensitivity")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    run(args.output, args.recompute)
