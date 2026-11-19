"""Enumerate a study's exact training tasks without starting training."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from experiments.shared.artifacts import ARTIFACT_ROOT
from experiments.shared.artifacts import REPOSITORY_ROOT
from experiments.shared.artifacts import fingerprint
from experiments.shared.artifacts import write_json

STUDIES = (
    "linear_prior_contamination",
    "htd_lapse_misspecification",
    "location_calibration_bias",
    "ces_contamination",
    "linear_inference_comparison",
)


def main(argv: list[str] | None = None) -> dict:
    """Print a task table and optionally persist the launch manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--campaign", required=True, help="name within experiments/artifacts/<study>/")
    parser.add_argument("--config", type=Path, help="override the study's default configuration")
    parser.add_argument("--kind", choices=("all", "policies", "oracles", "finetune"), default="all")
    parser.add_argument("--source-root", type=Path, help="nominal checkpoint campaign for HTD fine-tuning")
    parser.add_argument("--output", type=Path, help="write an immutable launch manifest")
    args = parser.parse_args(argv)
    if (
        not args.campaign
        or Path(args.campaign).name != args.campaign
        or args.campaign in (".", "..", "legacy", "archive", "campaigns", "figures")
    ):
        parser.error("campaign must be a new single directory name; archive/layout names are reserved")
    study = importlib.import_module(f"experiments.studies.{args.study}.study")
    campaign = getattr(study, "CAMPAIGN_ROOT", ARTIFACT_ROOT / args.study) / args.campaign
    tasks = study.planned_tasks(
        config_path=args.config, campaign=campaign, kind=args.kind, source_root=args.source_root
    )
    if not tasks:
        parser.error("the selected configuration produces no tasks")
    outputs = [task.output_dir for task in tasks]
    if len(set(outputs)) != len(outputs):
        raise ValueError("multiple tasks would write the same output directory")
    records = [task.record() for task in tasks]
    payload = {
        "schema_version": 1,
        "study": args.study,
        "campaign": args.campaign,
        "repository_root": str(REPOSITORY_ROOT),
        "tasks": records,
        "tasks_sha256": fingerprint(records),
    }
    print("index\tseed\trole\talpha\tscenario\tinitialization\toutput")
    for index, task in enumerate(tasks):
        print(
            f"{index}\t{task.seed}\t{task.role}\t{task.alpha:g}\t{task.scenario}\t{task.initialization}\t{task.output_dir}"
        )
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite a launch manifest: {args.output}")
        write_json(args.output, payload)
    return payload


if __name__ == "__main__":
    main()
