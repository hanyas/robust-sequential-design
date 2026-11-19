"""Report saved inference-comparison scores, keeping training seeds visible."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.statistics import paired_mean_summary


def report(evaluation_dir: Path, output_dir: Path, *, bootstrap_draws: int | None = None) -> Path:
    """Compute conditional trajectory intervals for each trained policy."""
    if not (evaluation_dir / "_SUCCESS").is_file():
        raise ValueError("incomplete evaluation")
    verify_checksums(evaluation_dir)
    metadata = json.loads((evaluation_dir / "metadata.json").read_text())
    settings = metadata["config"]["evaluation"]
    draws = settings["bootstrap_draws"] if bootstrap_draws is None else bootstrap_draws
    with np.load(evaluation_dir / "metrics.npz", allow_pickle=False) as arrays:
        scores = arrays["spce_utilities"]
    summaries = paired_mean_summary(scores, num_draws=draws, seed=settings["evaluation_seed"])
    rows = [
        {
            **identity,
            "spce_mean": summary["mean"],
            "spce_ci95_lower": summary["lower"],
            "spce_ci95_upper": summary["upper"],
        }
        for identity, summary in zip(metadata["policies"], summaries, strict=True)
    ]
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        output_dir / "summary.json",
        {
            **metadata,
            "rows": rows,
            "bootstrap_draws": draws,
            "uncertainty": "paired trajectory bootstrap conditional on checkpoints and shared contrast bank; rows retain individual training seeds",
            "scores_sha256": file_hash(evaluation_dir / "metrics.npz"),
        },
    )
    with (output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mark_complete(output_dir, required=("summary.json", "summary.csv"))
    return output_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int)
    args = parser.parse_args(argv)
    return report(args.evaluation_dir, args.output_dir, bootstrap_draws=args.bootstrap_draws)


if __name__ == "__main__":
    main()
