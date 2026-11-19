"""Render the pointwise-gain figure from its TikZ style and CSV table."""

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
    if recompute or not (output / "pointwise_gain.csv").exists():
        calculate(output)
    render_tikz(output, "pointwise_gain", Path(__file__).parent, ["pointwise_gain"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURE_ROOT / "pointwise_gain")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    run(args.output, args.recompute)
