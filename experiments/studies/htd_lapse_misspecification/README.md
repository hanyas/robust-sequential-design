# HTD lapse misspecification

Nominal and robust policies assume lapse probability 0.01 and unit discount
exponents. A scenario's oracle trains with its true lapse probability. Evaluation
uses that true likelihood for trajectories and sPCE. Log-report scoring uses the
nominal HTD likelihood and an independent nominal-prior normalization bank.

`policies.toml` retains the nominal/robust fixed entropy multiplier 0.02.
`config.toml` retains the lapse-oracle exponential schedule from 0.1 to 0.01 over
2,500 epochs. These are intentionally separate recipes. Training alpha values
and report alpha values have separate configuration sections.

```bash
python -m experiments.plan --study htd_lapse_misspecification --campaign paper-v2 \
  --output experiments/artifacts/htd_lapse_misspecification/paper-v2/manifest.json
python -m experiments.studies.htd_lapse_misspecification.evaluate \
  --checkpoint-root experiments/artifacts/htd_lapse_misspecification/paper-v2 --seed 37 \
  --output-dir experiments/artifacts/htd_lapse_misspecification/paper-v2/evaluations/seed-37
python -m experiments.studies.htd_lapse_misspecification.report \
  --evaluation-dir experiments/artifacts/htd_lapse_misspecification/paper-v2/evaluations/seed-37 \
  --output-dir experiments/artifacts/htd_lapse_misspecification/paper-v2/reports/seed-37
```

Use `--lapse-probs` and `--alphas` to select configured comparisons, or
`--spce-only` to omit report scoring. The same scenario indices determine keys
when evaluating a subset. Historical bundles remain beneath
`experiments/artifacts/htd_lapse_misspecification/legacy/checkpoints/`.

Continuation and branching use **policy weights only**. Critics, target critics,
optimizers, and replay are freshly initialized. Continuation preserves the saved
entropy schedule offset and folds the training key with completed epochs:

```bash
python -m experiments.studies.htd_lapse_misspecification.continue_training \
  --checkpoint-dir PATH_TO_POLICY --additional-epochs 2500 --output-dir NEW_POLICY_DIRECTORY
```

For matched fine-tuning branches, use `experiments.plan --kind finetune
--source-root SOURCE_CAMPAIGN` with this study. `finetune.toml` requires a nominal
source at 2,500 completed epochs whose ending entropy multiplier is 0.01; the
fixed-0.02 nominal recipe does not meet that requirement. The source is validated
before training. Fine-tuning resets the standard-deviation output head once to
0.2 before tanh and starts its local 0.01-to-0.001 entropy schedule while retaining
global epoch labels. The direct `finetune` entry point supports `--dry-run`.
