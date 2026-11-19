"""Build the paper's oracle-regret tables from the completed campaign reports."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import ARTIFACT_ROOT
from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import crossed_bootstrap_means

SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
BANKS = [10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093]
DRAWS, BOOTSTRAP_SEED = 8192, 90871
ALPHAS = (0.8, 0.6, 0.4, 0.2)
OBJECTIVES = ("sibson", "arimoto")
LOCATION = ARTIFACT_ROOT / "location_calibration_bias" / "campaigns"
CES = ARTIFACT_ROOT / "ces_contamination" / "campaigns"
# Location cell means of the replication seeds, extracted from their checksum-verified evaluation bundles.
LOCATION_REPLICATION = ARTIFACT_ROOT / "paper_results" / "location_replication_cells.json"


def policy_id(alpha: float) -> str:
    """Policy identifier of an alpha.

    Args:
        alpha: float
            Robustness parameter; 1 denotes the nominal policy.

    Returns:
        str
            ``nominal``, or ``robust_`` followed by alpha with ``p`` as the decimal point.
    """
    return "nominal" if alpha == 1.0 else "robust_" + f"{alpha:g}".replace(".", "p")


def spce_sources() -> list[tuple[Path, str, str]]:
    """Report summaries (path, benchmark, objective) that hold the paper's sPCE cells.

    Returns:
        list[tuple[Path, str, str]]
            Summary path, benchmark and objective of each source.
    """
    seeds = "_".join(map(str, SEEDS))
    sources = []
    for objective in OBJECTIVES:
        sources += [
            (LOCATION / "bias_neg2_prime_seeds_20261003/reports/crossed_seeds_101_103_107_109_113"
             / objective / "summary.json", "location", objective),
            (LOCATION / f"bias_neg2_alpha_extension_20261004/reports/crossed_seeds_{seeds}"
             / objective / "summary.json", "location", objective),
            (LOCATION / "bias_neg2_low_alpha_20261004/reports/complete" / objective / "alpha_0p2/summary.json",
             "location", objective),
            (CES / "binary_full_spectrum_20261004/reports" / objective / "summary.json", "ces", objective),
        ]
    for name in ("binary_sibson_20261004", "binary_sibson_replication_20261004"):
        sources.append((CES / name / "reports/sibson/summary.json", "ces", "sibson"))
    return sources


def collect_spce_cells() -> tuple[dict, list[dict]]:
    """Collect checksum-verified sPCE cell means from the report summaries.

    Returns:
        tuple[dict, list[dict]]
            Cell means keyed by (benchmark, objective, policy, training seed, bank), and the path and
            hash of each source.
    """
    values, provenance = {}, []

    def add(benchmark, objective, cells):
        for cell in cells:
            if benchmark == "location" and cell.get("bias") != -2:
                continue
            if benchmark == "ces" and cell.get("condition") != "binary":
                continue
            key = benchmark, objective, cell["policy_id"], cell["training_seed"], cell["evaluation_seed"]
            if key in values:
                np.testing.assert_allclose(values[key], cell["spce_mean"], rtol=0, atol=1e-12)
            values[key] = cell["spce_mean"]

    for path, benchmark, objective in spce_sources():
        verify_checksums(path.parent)
        if not (path.parent / "_SUCCESS").is_file():
            raise ValueError(f"incomplete report: {path.parent}")
        summary = json.loads(path.read_text())
        if summary["evaluation_seeds"] != BANKS:
            raise ValueError(f"unexpected evaluation banks: {path}")
        if summary["configuration"]["num_trajectories"] != 4096 or summary["configuration"]["num_spce_samples"] != 262144:
            raise ValueError(f"unexpected evaluation size: {path}")
        provenance.append(dict(path=str(path.relative_to(ARTIFACT_ROOT)), sha256=file_hash(path)))
        add(benchmark, objective, summary["cells"])
    replication = json.loads(LOCATION_REPLICATION.read_text())
    provenance.append(dict(path=str(LOCATION_REPLICATION.relative_to(ARTIFACT_ROOT)), sha256=file_hash(LOCATION_REPLICATION)))
    for objective in OBJECTIVES:
        add("location", objective, [c for c in replication["cells"] if c["objective"] == objective])
    return values, provenance


def interval(draws: np.ndarray) -> list[float]:
    """Central 95% percentile interval.

    Args:
        draws: np.ndarray
            Bootstrap draws.

    Returns:
        list[float]
            The 2.5% and 97.5% quantiles.
    """
    return np.quantile(draws, [0.025, 0.975]).tolist()


def spce_regret(values: dict) -> dict:
    """Mean-sPCE regret (oracle minus policy) and its crossed-bootstrap interval.

    Args:
        values: dict
            Cell means from ``collect_spce_cells``.

    Returns:
        dict
            ``(regret, interval)`` keyed by (benchmark, objective, alpha).
    """

    def matrix(benchmark, objective, policy):
        return np.asarray([[values[benchmark, objective, policy, s, b] for b in BANKS] for s in SEEDS])

    result = {}
    for benchmark in ("location", "ces"):
        for policy in ("nominal", "oracle"):
            np.testing.assert_allclose(
                matrix(benchmark, "sibson", policy), matrix(benchmark, "arimoto", policy), rtol=0, atol=1e-12
            )
        for objective in OBJECTIVES:
            oracle = matrix(benchmark, objective, "oracle")
            for alpha in (1.0, *ALPHAS):
                regret = oracle - matrix(benchmark, objective, policy_id(alpha))
                draws = crossed_bootstrap_means(regret, num_draws=DRAWS, seed=BOOTSTRAP_SEED)["joint"]
                result[benchmark, objective, alpha] = (float(regret.mean()), interval(draws))
    return result


def cvar_regret(provenance: list[dict]) -> dict:
    """CVaR-10% regret (oracle minus policy) and its interval from the saved paired draws.

    Args:
        provenance: list[dict]
            Source records, extended in place with the CVaR report files.

    Returns:
        dict
            ``(regret, interval)`` keyed by (benchmark, objective, alpha).
    """
    result = {}
    for benchmark, root in (("location", LOCATION), ("ces", CES)):
        baselines = None
        for objective in OBJECTIVES:
            source = root / f"{objective}_spce_cvar_20261005"
            checksums = json.loads((source / "checksums.json").read_text())
            for name in ("summary.json", "bootstrap.npz"):
                if file_hash(source / name) != checksums[name]:
                    raise ValueError(f"checksum mismatch: {source / name}")
                provenance.append(dict(path=str((source / name).relative_to(ARTIFACT_ROOT)), sha256=checksums[name]))
            summary = json.loads((source / "summary.json").read_text())
            if summary["plan"]["bootstrap_seed"] != BOOTSTRAP_SEED:
                raise ValueError(f"unexpected bootstrap seed: {source}")
            with np.load(source / "bootstrap.npz", allow_pickle=False) as data:
                policies = data["policy_id"].tolist()
                tail = np.flatnonzero(np.isclose(data["tail_fractions"], 0.1)).item()
                draws = data["tail_draws"][:, :, tail].copy()
                per_seed = data["per_training_seed_cvar"][:, :, tail].copy()
            if draws.shape != (len(policies), DRAWS) or per_seed.shape[1] != len(SEEDS):
                raise ValueError(f"unexpected bootstrap shapes: {source}")
            rows = {row["policy_id"]: row for row in summary["rows"]}
            estimates = np.array(
                [next(t for t in rows[p]["tails"] if t["tail_fraction"] == 0.1)["cvar_nats"] for p in policies]
            )
            np.testing.assert_allclose(estimates, per_seed.mean(axis=1), rtol=0, atol=1e-12)
            nominal, oracle = policies.index("nominal"), policies.index("oracle")
            if baselines is None:
                baselines = draws[[nominal, oracle]]
            np.testing.assert_allclose(draws[[nominal, oracle]], baselines, rtol=0, atol=1e-12)
            for alpha in (1.0, *ALPHAS):
                index = policies.index(policy_id(alpha))
                regret = float(estimates[oracle] - estimates[index])
                result[benchmark, objective, alpha] = (regret, interval(draws[oracle] - draws[index]))
    return result


TABLE = r"""% Combined oracle-regret table, generated by experiments/paper/tables.py.
\begin{table}[!t]
    \centering
    \fontsize{8}{9}\selectfont
    \setlength{\tabcolsep}{1pt}
    \renewcommand{\arraystretch}{1.10}

    % Align estimates at their final digit and intervals at their opening bracket.
    \newlength{\PREFIXCombinedMeanValueWidth}
    \newlength{\PREFIXCombinedMeanIntervalWidth}
    \settowidth{\PREFIXCombinedMeanValueWidth}{$0.00$}
    \settowidth{\PREFIXCombinedMeanIntervalWidth}{{\scriptsize$[0.00,\,0.00]$}}
    \newcommand{\spceci}[3]{%
        \makebox[\PREFIXCombinedMeanValueWidth][r]{$#1$}%
        \hspace{0.25em}%
        \makebox[\PREFIXCombinedMeanIntervalWidth][l]{{\scriptsize$[#2,\,#3]$}}%
    }
    \newlength{\PREFIXCombinedTailValueWidth}
    \newlength{\PREFIXCombinedTailIntervalWidth}
    \settowidth{\PREFIXCombinedTailValueWidth}{$0.00$}
    \settowidth{\PREFIXCombinedTailIntervalWidth}{{\scriptsize$[0.00,\,0.00]$}}
    \newcommand{\cvarci}[3]{%
        \makebox[\PREFIXCombinedTailValueWidth][r]{$#1$}%
        \hspace{0.25em}%
        \makebox[\PREFIXCombinedTailIntervalWidth][l]{{\scriptsize$[#2,\,#3]$}}%
    }

    \resizebox{\columnwidth}{!}{%
    \begin{tabular}{@{}c @{\hspace{0.6em}} cc @{\hspace{0.6em}} cc@{}}
        \toprule
        & \multicolumn{2}{c}{Sibson} & \multicolumn{2}{c}{Arimoto} \\
        \cmidrule(lr){2-3}
        \cmidrule(lr){4-5}
        $\alpha$ & {\scriptsize sPCE (nats) $\downarrow$} & {\scriptsize CVaR-10\% (nats) $\downarrow$} & {\scriptsize sPCE (nats) $\downarrow$} & {\scriptsize CVaR-10\% (nats) $\downarrow$} \\
        \midrule
ROWS
        \bottomrule
    \end{tabular}%
    }

    \small
    \caption{
        CAPTION
    }
    \label{LABEL}
\end{table}
"""
CAPTIONS = {
    "location": "Source localization under sensor calibration bias.",
    "ces": "Preference elicitation under response misspecification.",
}
LABELS = {"location": "tab:localization-spce-cvar", "ces": "tab:ces-spce-cvar"}
PREFIXES = {"location": "loc", "ces": "ces"}
FILES = {"location": "localization.tex", "ces": "ces.tex"}


def cell(macro: str, value: float, bounds: list[float]) -> str:
    """Format one table entry as a LaTeX macro call.

    Args:
        macro: str
            Macro name, ``spceci`` or ``cvarci``.
        value: float
            Point estimate.
        bounds: list[float]
            Interval bounds.

    Returns:
        str
            Macro call with two-decimal arguments.
    """
    return "\\" + macro + "{" + "}{".join(f"{x:.2f}" for x in (value, *bounds)) + "}"


def render(benchmark: str, spce: dict, cvar: dict) -> str:
    """Render one benchmark's LaTeX table.

    Args:
        benchmark: str
            ``location`` or ``ces``.
        spce: dict
            Mean-sPCE regrets from ``spce_regret``.
        cvar: dict
            CVaR regrets from ``cvar_regret``.

    Returns:
        str
            The complete table environment.
    """
    rows = []
    for alpha in (1.0, *ALPHAS):
        entries = [f"${alpha:.1f}$"]
        for objective in OBJECTIVES:
            entries.append(cell("spceci", *spce[benchmark, objective, alpha]))
            entries.append(cell("cvarci", *cvar[benchmark, objective, alpha]))
        line = "        " + " & ".join(entries) + r" \\"
        if alpha == 1.0:
            rows += [r"        \rowcolor{black!5}", line, r"        \midrule"]
        else:
            rows += [line] + ([r"        \addlinespace[4pt]"] if alpha != ALPHAS[-1] else [])
    caption = CAPTIONS[benchmark] + (
        " Regret relative to the oracle, evaluated using sPCE and lower-tail CVaR of trajectory-level sPCE"
        " contributions. Brackets show confidence intervals."
    )
    return (
        TABLE.replace("PREFIX", PREFIXES[benchmark])
        .replace("ROWS", "\n".join(rows))
        .replace("CAPTION", caption)
        .replace("LABEL", LABELS[benchmark])
    )


def displayed_cells(text: str) -> dict[tuple[str, int, str], tuple[str, ...]]:
    """Parse the displayed numbers of each uncommented table row.

    Args:
        text: str
            LaTeX table source.

    Returns:
        dict[tuple[str, int, str], tuple[str, ...]]
            Displayed numbers keyed by (alpha, column, macro).
    """
    cells = {}
    for line in text.splitlines():
        line = line.strip()
        match = re.match(r"\$(\d\.\d)\$ &", line)
        if line.startswith("%") or match is None:
            continue
        found = re.findall(r"\\(spceci|cvarci)\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", line)
        for column, (macro, *numbers) in enumerate(found):
            cells[match.group(1), column, macro] = tuple(numbers)
    return cells


def compare(generated: str, published: str) -> list[str]:
    """List the displayed cells that differ between two tables.

    Args:
        generated: str
            Generated LaTeX table.
        published: str
            Existing LaTeX table.

    Returns:
        list[str]
            One line per differing cell, or a single line when the cell sets differ.
    """
    ours, theirs = displayed_cells(generated), displayed_cells(published)
    if ours.keys() != theirs.keys():
        return [f"cell sets differ: {sorted(ours.keys() ^ theirs.keys())}"]
    return [f"alpha {k[0]} column {k[1]} {k[2]}: {theirs[k]} -> {ours[k]}" for k in sorted(ours) if ours[k] != theirs[k]]


def main(argv: list[str] | None = None) -> dict:
    """Write the LaTeX tables and their statistics, optionally comparing them with existing tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT / "paper" / "tables")
    parser.add_argument("--paper-tables", type=Path, help="directory with localization.tex and ces.tex to compare")
    args = parser.parse_args(argv)
    values, provenance = collect_spce_cells()
    spce, cvar = spce_regret(values), cvar_regret(provenance)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    differences = {}
    for benchmark, name in FILES.items():
        text = render(benchmark, spce, cvar)
        (args.output_dir / name).write_text(text)
        if args.paper_tables is not None:
            differences[name] = compare(text, (args.paper_tables / name).read_text())
    statistics = dict(
        training_seeds=SEEDS,
        evaluation_seeds=BANKS,
        num_trajectories_per_cell=4096,
        spce_denominator_terms=262144,
        tail_fraction=0.1,
        bootstrap_draws=DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED,
        regret=[
            dict(benchmark=b, objective=o, alpha=a, metric=metric, regret_nats=v, interval_95=ci)
            for metric, table in (("spce", spce), ("cvar_10", cvar))
            for (b, o, a), (v, ci) in sorted(table.items())
        ],
        sources=provenance,
    )
    write_json(args.output_dir / "table_statistics.json", statistics)
    for name, lines in differences.items():
        print(f"{name}: {'matches the published table' if not lines else f'{len(lines)} displayed cells differ'}")
        for line in lines:
            print("   ", line)
    print(args.output_dir)
    return differences


if __name__ == "__main__":
    main()
