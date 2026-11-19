"""Render Figure 2 using the current paper TikZ styles and 100-point table."""

import argparse
from pathlib import Path

from experiments.studies.robustness_mechanisms.render import ARTIFACT_ROOT, render_tikz
from .model import export


def run(output, recompute=False):
    if recompute or not (output / "pointwise_gain.csv").exists():
        export(output)
    render_tikz(output, "pointwise_gain", Path(__file__).parent, ["pointwise_gain"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "pointwise_gain")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    run(args.output, args.recompute)
