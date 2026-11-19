"""Render the accepted design-value spectrum and selected-design progression."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.studies.robustness_mechanisms.render import ARTIFACT_ROOT
from . import model

NAMES = ("Log", "Sibson", "Arimoto")
COLORS = (".05", ".3", ".53")
LINES = ("-", (0, (3, 1.5)), (0, (4, 1.5, 0.7, 1.5)))
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.linewidth": 0.5,
    "pdf.fonttype": 42,
}


def decorate(ax):
    ax.tick_params(direction="in", top=True, right=True, width=0.5)
    ax.grid(color=".88", lw=0.4)
    ax.grid(False, which="minor")
    for spine in ax.spines.values():
        spine.set_color(".4")


def save(fig, output, stem):
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_objectives(output, values, prefix="spectrum", alphas=model.SPECTRUM_ALPHAS, annotate_optima=False):
    designs = np.arange(1, 11)
    columns = min(3, len(alphas))
    rows = (len(alphas) + columns - 1) // columns
    with plt.rc_context(STYLE):
        fig, grid = plt.subplots(
            rows, columns, figsize=(2.8 * columns, 2.9 * rows), sharey=True, squeeze=False, layout="constrained"
        )
        axes = grid.ravel()
        for a, ax, vv in zip(alphas, axes, values):
            for i, (name, color, line) in enumerate(zip(NAMES, COLORS, LINES)):
                ax.plot(
                    designs, vv[i], color=color, ls=line, lw=1.05, marker="o", ms=3, mfc="white", mew=0.65, label=name
                )
                best = vv[i].argmax()
                ax.plot(best + 1, vv[i, best], marker="*", ms=9, color=color, ls="none", zorder=10)
                if annotate_optima:
                    # Label the selected design; the star sits on the actual value.
                    offset = -13 if i == 1 else 10
                    ax.annotate(
                        str(best + 1),
                        (best + 1, vv[i, best]),
                        xytext=(0, offset),
                        textcoords="offset points",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=color,
                    )
            ymax = float(np.ceil(values.max() / 0.2) * 0.2 + 0.1)
            ax.set(xlabel="Design", xlim=(0.6, 10.4), ylim=(0, ymax), title=rf"$\alpha={a:g}$")
            ax.set_xticks(designs)
            decorate(ax)
        for ax in axes[::columns]:
            ax.set_ylabel("Design value (nats)")
        for ax in axes[len(alphas) :]:
            fig.delaxes(ax)
        legend = axes[0].legend(
            loc="center",
            bbox_to_anchor=(0.5, 0.48),
            fontsize=8,
            fancybox=False,
            edgecolor=".45",
            framealpha=1,
            handlelength=1.4,
            ncol=3,
            columnspacing=0.65,
            handletextpad=0.4,
        )
        legend.get_frame().set_linewidth(0.3)
        save(fig, output, prefix)


def plot_selected_designs(output, alphas, best, prefix="progression"):
    markers = np.round(np.linspace(0.1, 1, 10), 1)
    marker_indices = np.array([np.argmin(abs(alphas - alpha)) for alpha in markers])
    np.testing.assert_allclose(alphas[marker_indices], markers, rtol=0, atol=1e-12)
    xlim, ylim = (0.08, 1.02), (0.5, 10.5)
    # Continue the endpoint levels into the small axis margins so both shaded
    # regions reach the plot border. The fill follows the same step convention.
    fill_alphas = np.r_[xlim[0], alphas, xlim[1]]
    fill_best = np.vstack([best[0], best, best[-1]])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.5, 2.9), layout="constrained")
        ax.fill_between(fill_alphas, fill_best[:, 2], ylim[1], step="mid", color=".92", lw=0, zorder=0)
        ax.fill_between(fill_alphas, ylim[0], fill_best[:, 1], step="mid", color=".70", lw=0, zorder=0)
        for i, (name, color, line) in enumerate(zip(NAMES, COLORS, LINES)):
            ax.step(alphas, best[:, i], where="mid", color=color, ls=line, lw=1.05, label=name)
            ax.plot(
                alphas[marker_indices],
                best[marker_indices, i],
                ls="none",
                marker="o",
                color=color,
                mfc="white",
                ms=4,
                mew=0.8,
                zorder=3,
            )
        ax.set(xlabel=r"$\alpha$", ylabel="Selected design", xlim=xlim, ylim=ylim)
        ax.set_xticks(markers)
        ax.set_yticks(np.arange(1, 11))
        decorate(ax)
        legend = ax.legend(
            loc="upper right", fontsize=8, fancybox=False, edgecolor=".45", framealpha=1, handlelength=1.4
        )
        legend.get_frame().set_linewidth(0.3)
        save(fig, output, prefix)


def calculate(output):
    output.mkdir(parents=True, exist_ok=True)
    alphas = model.PROGRESSION_ALPHAS
    values, error = model.evaluate(alphas=alphas)
    with (output / "values.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "design", *NAMES])
        for a, vv in zip(alphas, values):
            writer.writerows([a, d + 1, *vv[:, d]] for d in range(values.shape[-1]))
    ordered = np.sort(values, axis=-1)
    validation = dict(
        max_crosscheck_error=error,
        alpha_points=len(alphas),
        designs=values.shape[-1],
        latent_states=model.RARE_STATES + 2,
        alphas=alphas.tolist(),
        optima=(values.argmax(axis=-1) + 1).tolist(),
        runner_up_gaps=(ordered[..., -1] - ordered[..., -2]).tolist(),
    )
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")


def run(output, recompute=False):
    if recompute or not (output / "values.csv").exists():
        calculate(output)
    table = np.genfromtxt(output / "values.csv", delimiter=",", names=True)
    alphas = np.unique(table["alpha"])
    values = np.stack([np.column_stack([table[name][table["alpha"] == a] for name in NAMES]).T for a in alphas])
    indices = np.array([np.argmin(abs(alphas - a)) for a in model.SPECTRUM_ALPHAS])
    np.testing.assert_allclose(alphas[indices], model.SPECTRUM_ALPHAS, atol=1e-12, rtol=0)
    plot_objectives(output, values[indices])
    plot_selected_designs(output, alphas, values.argmax(axis=-1) + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "design_selection")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    run(args.output, args.recompute)
