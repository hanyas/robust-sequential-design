# Experiments

Run commands from the repository root in the project's Python environment
(`pip install -e ".[experiments]"`). Each study reproduces one part of the paper:

| Study | Paper result |
|---|---|
| [`studies/location_calibration_bias`](studies/location_calibration_bias/README.md) | Source localization under sensor calibration bias (Table `tab:localization-spce-cvar`) |
| [`studies/ces_contamination`](studies/ces_contamination/README.md) | Preference elicitation under extreme response style (Table `tab:ces-spce-cvar`) |
| [`studies/robustness_mechanisms`](studies/robustness_mechanisms/README.md) | Contamination-sensitivity and design-selection figures |
| [`paper/tables.py`](paper/tables.py) | Builds both result tables from the completed campaign reports |

## Files and responsibilities

| File | Responsibility |
|---|---|
| `studies/<study>/config.toml` | Assumed model, true process, training, evaluation and logging settings |
| `studies/<study>/study.py` | Models, policy roles, task definitions and checkpoint loading |
| `studies/<study>/train.py` | Train one policy and save its checkpoint |
| `studies/<study>/evaluate.py` | Simulate deployment under the true process and save pointwise sPCE |
| `studies/<study>/report.py` | Crossed training-seed/evaluation-bank statistics and oracle regret |
| `studies/<study>/cvar_report.py` | Lower-tail (CVaR-10%) regret from saved evaluations |
| `plan.py` | Enumerate training tasks and write a launch manifest |
| `run.py` | Validate a manifest and execute its tasks |
| `shared/` | Network builders, monitoring, provenance, artifact handling and statistics |
| `launchers/slurm/` | Submit the same tasks as a Slurm array |

## Plan and launch

The manifest records the seed, role, alpha, scenario, output directory,
configuration checksum and command arguments for every task. Planning does not
start training.

```bash
python -m experiments.plan --study location_calibration_bias --campaign my_campaign \
  --output experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json

python -m experiments.run \
  --manifest experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json \
  --all --dry-run

# Execute one task locally; use --all to run the manifest sequentially.
python -m experiments.run \
  --manifest experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json \
  --task-index 0

# Submit the same manifest as a Slurm array.
bash experiments/launchers/slurm/submit.sh \
  experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json
```

Use `--kind policies` or `--kind oracles` to select part of a comparison and
`--config PATH` for another configuration; a changed configuration invalidates an
existing plan. `RSED_PYTHON` selects the interpreter and `REPO_ROOT` the checkout
for Slurm; the supplied script defaults to the `deltausers` account and `delta`
GPU partition. The CES study also has a self-contained campaign workflow
(`studies/ces_contamination/campaign.py`). Evaluation and reporting commands are
in each study README.

## Paper tables

```bash
python -m experiments.paper.tables --paper-tables PATH_TO_PAPER/tables
```

writes `localization.tex`, `ces.tex` and `table_statistics.json` to
`experiments/artifacts/paper/tables/` and, with `--paper-tables`, lists any
displayed number that differs from the given tables.

## Artifacts

```text
experiments/artifacts/<study>/campaigns/<campaign>/
    manifest.json                     # reviewed task list
    checkpoints/<seed>/<policy-id>/
    evaluations/...
    reports/...
```

Runs record resolved configuration, source and dependency versions, seed
conventions, output checksums and a `_SUCCESS` marker; incomplete attempts have
no completion marker. Each evaluation stores `metrics.npz` with pointwise scores,
so reports can be regenerated without repeating evaluation. The
`experiments/artifacts/` tree is excluded from Git.
