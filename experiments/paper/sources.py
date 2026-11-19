"""Frozen paper campaigns: training seeds, evaluation banks and the reports and evaluations behind each table."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from experiments.shared.artifacts import ARTIFACT_ROOT

SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
BANKS = [10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093]
OBJECTIVES = ("sibson", "arimoto")
# Alpha 0.1 is excluded: its policies were not trained for every seed.
CVAR_POLICIES = ["nominal", *[f"robust_0p{i}" for i in range(9, 1, -1)], "oracle"]
CAMPAIGNS = {
    "location_bias": ARTIFACT_ROOT / "location_bias" / "campaigns",
    "ces_contamination": ARTIFACT_ROOT / "ces_contamination" / "campaigns",
}
# Location cell means of the replication seeds, extracted from their checksum-verified evaluation bundles.
LOCATION_REPLICATION = ARTIFACT_ROOT / "paper_results" / "location_replication_cells.json"


def report_summaries() -> list[tuple[Path, str, str]]:
    """Report summaries that hold the paper's sPCE cells.

    Returns:
        list[tuple[Path, str, str]]
            Summary path, benchmark and objective of each report.
    """
    location, ces = CAMPAIGNS["location_bias"], CAMPAIGNS["ces_contamination"]
    seeds = "_".join(map(str, SEEDS))
    summaries = []
    for objective in OBJECTIVES:
        summaries += [
            (location / "bias_neg2_prime_seeds_20261003/reports/crossed_seeds_101_103_107_109_113"
             / objective / "summary.json", "location", objective),
            (location / f"bias_neg2_alpha_extension_20261004/reports/crossed_seeds_{seeds}"
             / objective / "summary.json", "location", objective),
            (location / "bias_neg2_low_alpha_20261004/reports/complete" / objective / "alpha_0p2/summary.json",
             "location", objective),
            (ces / "binary_full_spectrum_20261004/reports" / objective / "summary.json", "ces", objective),
        ]
    for name in ("binary_sibson_20261004", "binary_sibson_replication_20261004"):
        summaries.append((ces / name / "reports/sibson/summary.json", "ces", "sibson"))
    return summaries


def cvar_inputs(study: str, objective: str) -> Iterator[Path]:
    """Saved evaluations of one study and objective on the paper's training-seed by bank grid.

    Args:
        study: str
            ``location_bias`` or ``ces_contamination``.
        objective: str
            ``sibson`` or ``arimoto``.

    Returns:
        Iterator[Path]
            One directory per training seed, bank and contributing campaign, in the order that decides
            which duplicate cohort is retained.
    """
    if objective not in OBJECTIVES:
        raise ValueError("objective must be sibson or arimoto")
    root = CAMPAIGNS[study]
    for seed in SEEDS:
        replication = seed not in SEEDS[:5]
        for bank in BANKS:
            if study == "location_bias":
                original = "bias_neg2_prime_seeds_" + ("replication_" if replication else "") + "20261003"
                for name in (original, "bias_neg2_alpha_extension_20261004", "bias_neg2_low_alpha_20261004"):
                    yield root / name / "evaluations/main" / objective / "bias_neg2" / f"seed_{seed}" / f"bank_{bank}"
            else:
                original = "binary_sibson_" + ("replication_" if replication else "") + "20261004"
                names = (original, "binary_full_spectrum_20261004") if objective == "sibson" else ("binary_full_spectrum_20261004",)
                for name in names:
                    yield root / name / "evaluations" / objective / "binary" / f"seed_{seed}" / f"bank_{bank}"


def cvar_report(study: str, objective: str) -> Path:
    """Frozen lower-tail analysis of one study and objective that the paper tables read."""
    return CAMPAIGNS[study] / f"{objective}_spce_cvar_20261005"
