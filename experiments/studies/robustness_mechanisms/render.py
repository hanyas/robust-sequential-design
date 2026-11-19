"""Shared TikZ rendering for the mechanistic figures; build files stay temporary."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from experiments.shared.artifacts import ARTIFACT_ROOT

FIGURE_ROOT = ARTIFACT_ROOT / "robustness_mechanisms"


def render_tikz(output, stem, source, panels):
    """Export TikZ panels next to their CSV data and compile a PDF and PNG preview.

    Args:
        output
            Figure directory holding the CSV data.
        stem
            File name stem of the preview.
        source
            Directory with the ``<panel>.tex`` style sources.
        panels
            Panel names, stacked vertically.
    """
    output.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        shutil.copy2(source / f"{panel}.tex", output / f"{panel}.tikz")
    with tempfile.TemporaryDirectory(prefix="mechanistic_figure_") as directory:
        build = Path(directory)
        figures = build / "figures"
        figures.mkdir()
        for path in output.iterdir():
            if path.suffix in (".csv", ".tikz"):
                shutil.copy2(path, figures / path.name)
        body = "\\\\[0.3cm]\n".join(r"\input{figures/" + panel + ".tikz}" for panel in panels)
        document = (
            r"\documentclass[border=4pt]{standalone}"
            "\n"
            r"\usepackage{amsmath,amssymb,pgfplots}"
            "\n"
            r"\pgfplotsset{compat=1.18}"
            "\n"
            r"\let\oldxi\xi\renewcommand{\xi}{\raisebox{0.05ex}{\scalebox{0.9}{$\oldxi$}}}"
            "\n"
            r"\newcommand{\timesit}[1]{\text{\fontfamily{ptm}\itshape #1}}"
            "\n"
            r"\begin{document}\begin{tabular}{@{}c@{}}"
            "\n" + body + "\n" + r"\end{tabular}\end{document}" + "\n"
        )
        (build / "figure.tex").write_text(document)
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "figure.tex"],
            cwd=build,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-8000:])
        shutil.copy2(build / "figure.pdf", output / f"{stem}.pdf")
        subprocess.run(
            ["pdftoppm", "-r", "200", "-png", "-singlefile", str(build / "figure.pdf"), str(output / stem)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
