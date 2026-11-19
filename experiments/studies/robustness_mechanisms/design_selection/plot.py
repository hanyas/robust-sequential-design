"""Export the paper's design-selection table and render its TikZ figure."""

import argparse
import json
import math
from pathlib import Path

from experiments.studies.robustness_mechanisms.render import ARTIFACT_ROOT, render_tikz
from . import model

HEADER = "alpha,log,sibson,arimoto,sibson_display,arimoto_display"


def format_row(row):
    """Format one table row as CSV, with ``NaN`` for missing selections.

    Args:
        row
            Row from ``model.paper_table``.

    Returns:
        str
            CSV line.
    """
    return ",".join(f"{value:.1f}" if index == 0 else ("NaN" if value is None else str(int(value)))
                    for index, value in enumerate(row))


def calculate(output):
    """Write the design-selection table and its validation record.

    Args:
        output
            Figure directory.
    """
    output.mkdir(parents=True, exist_ok=True)
    rows = model.paper_table()
    (output / "design_selection.csv").write_text("\n".join([HEADER, *map(format_row, rows)]) + "\n")
    fine = [round(0.1 + 0.01 * i, 2) for i in range(81)]
    switches = {name: model.switch_points(model.paper_success(), criterion, fine)[1]
                for criterion, name in ((1, "sibson"), (2, "arimoto"))}
    _, error = model.evaluate(model.paper_success(), alphas=fine)
    validation = dict(
        paper_designs=model.PAPER_DESIGNS,
        max_crosscheck_error=error,
        switch_points={name: [dict(alpha=alpha, rounded=round(alpha, 1), design=design) for alpha, design in values]
                       for name, values in switches.items()},
    )
    assert all(math.isfinite(alpha) for values in switches.values() for alpha, _ in values)
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")


def run(output, recompute=False):
    """Compute missing figure data, then render the figure.

    Args:
        output
            Figure directory.
        recompute
            Recompute the CSV data even when present.
    """
    if recompute or not (output / "design_selection.csv").exists():
        calculate(output)
    render_tikz(output, "design_selection", Path(__file__).parent, ["design_selection"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "design_selection")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    run(args.output, args.recompute)
