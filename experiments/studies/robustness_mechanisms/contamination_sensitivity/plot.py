"""Render the contamination-sensitivity figure: the paper's location row and the variance row."""

import argparse
from pathlib import Path

from experiments.studies.robustness_mechanisms.render import FIGURE_ROOT, render_tikz
from .model import calculate


def run(output, recompute=False):
    """Compute missing figure data, then render the figure.

    Args:
        output
            Figure directory.
        recompute
            Recompute the CSV data even when present.
    """
    if recompute or not all(
        (output / f"{name}_{kind}.csv").exists()
        for name in ("location", "variance")
        for kind in ("density", "value", "report")
    ):
        calculate(output)
    render_tikz(output, "contamination_sensitivity", Path(__file__).parent, ["location_row", "variance_row"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURE_ROOT / "contamination_sensitivity")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    run(args.output, args.recompute)
