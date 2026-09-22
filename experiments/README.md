# Experiments

Run commands from the repository root in the project's Python environment.
The current study is [linear prior contamination](studies/linear_prior_contamination/README.md):
nominal and robust RSAC policies train under a Gaussian prior, while oracle
policies train under the true Gaussian-mixture prior. All training roles use the
same IBIS settings.

## Files and responsibilities

| File | Responsibility |
|---|---|
| `studies/<study>/config.toml` | Scientific assumptions, truth scenarios, training, evaluation, and reporting settings |
| `studies/<study>/study.py` | Models, scenarios, policy roles, task definitions, and checkpoint loading |
| `studies/<study>/train.py` | Train one policy and save its checkpoint |
| `studies/<study>/evaluate.py` | Simulate deployment and save pointwise scores |
| `studies/<study>/report.py` | Produce tables and confidence intervals from saved scores |
| `plan.py` | Enumerate training tasks and write a launch manifest |
| `run.py` | Validate a manifest and execute its tasks |
| `shared/` | Configuration adapters, network builders, provenance, artifact handling, and statistics |
| `launchers/slurm/` | Submit the same tasks as a Slurm array |

The linear study uses one `config.toml` for nominal, robust, and oracle policies.
`[model]` defines the assumed prior; `[truth]` defines the contaminating component
and mixture weights. `[experiment]` selects the training objective, seeds, alpha
grid, and horizon. See the study README for the complete section mapping.

## Plan and launch

The manifest records the seed, role, alpha, scenario, initialization, output
directory, configuration checksum, and command arguments for every task. Planning
does not start training; the dry run prints the commands that would execute.

The current linear configuration has five seeds. For each seed, the planner
creates one nominal policy, five robust policies, and five mixture-oracle
policies: **55 training tasks** in total. At zero contamination, evaluation reuses
the nominal policy as the oracle. The uniform random evaluation baseline needs
no training task.

```bash
python -m experiments.plan \
  --study linear_prior_contamination --campaign paper-v2 \
  --output experiments/artifacts/linear_prior_contamination/paper-v2/manifest.json

python -m experiments.run \
  --manifest experiments/artifacts/linear_prior_contamination/paper-v2/manifest.json \
  --all --dry-run

# Execute one task locally; use --all to run the manifest sequentially.
python -m experiments.run \
  --manifest experiments/artifacts/linear_prior_contamination/paper-v2/manifest.json \
  --task-index 0

# Submit the same manifest. Array bounds are calculated from its task count.
bash experiments/launchers/slurm/submit.sh \
  experiments/artifacts/linear_prior_contamination/paper-v2/manifest.json
```

Use `--kind policies` or `--kind oracles` to select part of a comparison.
`--config PATH` selects another unified configuration. A changed configuration
invalidates an existing plan; write a new manifest after editing it. Existing
manifest files are never overwritten.

Local execution and Slurm are alternative ways to run the same tasks. Slurm
resource options can follow the manifest argument; `RSED_PYTHON` selects the
interpreter and `REPO_ROOT` the checkout. The supplied Slurm script defaults to
the `deltausers` account and `delta` GPU partition; override these for another
cluster.

## Evaluate and report

After the required checkpoints are complete, evaluate one training seed and
build its report:

```bash
python -m experiments.studies.linear_prior_contamination.evaluate \
  --checkpoint-root experiments/artifacts/linear_prior_contamination/paper-v2 \
  --output-dir experiments/artifacts/linear_prior_contamination/paper-v2/evaluations/seed-37 \
  --seed 37

python -m experiments.studies.linear_prior_contamination.report \
  --evaluation-dir experiments/artifacts/linear_prior_contamination/paper-v2/evaluations/seed-37 \
  --output-dir experiments/artifacts/linear_prior_contamination/paper-v2/reports/seed-37
```

Repeat evaluation for each training seed you want to inspect. If planning used a
custom configuration, pass the same `--config PATH` to evaluation. Evaluation's
`--seed` selects checkpoints; `[evaluation].seed` supplies the fixed randomness
reused across policies, training seeds, and truth scenarios.

All policies are evaluated under the true DGP. Reports contain robust policies'
expected log scores using their checkpoint's alpha and Sibson or Arimoto report,
plus relative EIG gap reduction against the nominal and oracle policies. The
uniform random policy is included in the EIG comparison.

`[report].bootstrap_draws` controls the resamples used for 95% confidence
intervals. Reporting resamples saved trajectory scores with the same indices
across policies; it does not train policies or simulate new trajectories. Pass
`--bootstrap-draws N` to the report command to change this count for a new report.

## Source and artifacts

```text
experiments/
  plan.py, run.py
  shared/
  studies/linear_prior_contamination/
    README.md, config.toml
    study.py, train.py, evaluate.py, report.py
  launchers/slurm/
  artifacts/<study>/<campaign>/
    manifest.json             # Reviewed task list
    checkpoints/<seed>/<policy-id>/
    evaluations/<evaluation-id>/
    reports/<report-id>/
```

New runs record resolved configuration, source and dependency versions, seed
conventions, initialization provenance, output checksums, and a `_SUCCESS` marker.
Incomplete attempts have no completion marker. Reports record their input score
hash and write to a separate output directory. Each evaluation stores
`metrics.npz` with pointwise scores, allowing reports to be regenerated without
repeating evaluation.

The `experiments/artifacts/` tree is excluded from Git. Existing local archives
remain under `experiments/artifacts/<study>/legacy/`, with their original contents
and metadata intact. Loaders accept both the campaign layout and historical
checkpoint bundles; see the study README for the legacy checkpoint path and
report interpretation.
