# Linear prior contamination

The nominal and robust policies use the nominal Gaussian prior. Oracle policies
train on the contaminated Gaussian-mixture prior. All roles use IBIS with the
same particle count and rejuvenation settings. Deployment trajectories and sPCE
contrasts use the true mixture prior.
Each robust policy's expected log score is evaluated on trajectories generated
under that true DGP using the policy's designs. The normalized reporting density
uses the nominal prior and likelihood, with the alpha and objective recorded in
the policy checkpoint. Sibson tempers the likelihood; Arimoto tempers the joint
prior-likelihood. Gaussian reports are scored analytically. At zero contamination,
the nominal policy also supplies the oracle baseline for the separate EIG gap.

`config.toml` contains the shared scientific setup, training recipe, and
evaluation settings. All runs use the W&B group `linear-prior-contamination-rsac`;
the method, alpha, contamination weight, and seed identify each run.

| Section | Meaning |
|---|---|
| `[experiment]` | Objective, seeds, policy alpha grid, horizon, output root |
| `[model]` | Nominal Gaussian prior; the linear-Gaussian likelihood is fixed |
| `[truth]` | Mixture-weight grid and contaminating Gaussian component |
| `[training]` | Parallel simulation, optimization, and replay |
| `[inference]` | Shared IBIS particle and kernel settings |
| `[entropy]` | Learned multiplier and target decay |
| `[policy]`, `[critic]` | Network settings |
| `[callback]`, `[logging]` | Training monitoring |
| `[evaluation]` | Deployment evaluation seed, sample counts, and batching |
| `[report]` | Bootstrap draws for score and EIG summaries |

`[model]` describes the nominal assumption.
For mixture weight `s`, `[truth]` defines
`q_s = (1-s) * model prior + s * contamination prior`. The oracle trains under
this mixture at alpha 1. At `s=0`, the nominal policy is reused as the oracle.

`[experiment].alphas` controls the trained nominal/robust policies and the
checkpoints selected for evaluation. Each robust policy is scored only with
its trained alpha and objective; there is no independent reporting-alpha sweep.
Planning, training, and evaluation all default to `config.toml`. Historical
checkpoint metadata keeps its established format. Archived nominal/robust
policies used Kalman inference; the shared IBIS setup applies to new training.

```bash
python -m experiments.plan --study linear_prior_contamination --campaign paper-v2 \
  --output experiments/artifacts/linear_prior_contamination/paper-v2/manifest.json
# Run the planned training tasks using experiments.run or the shared Slurm launcher.
python -m experiments.studies.linear_prior_contamination.evaluate \
  --checkpoint-root experiments/artifacts/linear_prior_contamination/paper-v2 \
  --output-dir experiments/artifacts/linear_prior_contamination/paper-v2/evaluations/seed-37 --seed 37
python -m experiments.studies.linear_prior_contamination.report \
  --evaluation-dir experiments/artifacts/linear_prior_contamination/paper-v2/evaluations/seed-37 \
  --output-dir experiments/artifacts/linear_prior_contamination/paper-v2/reports/seed-37
```

For a single oracle, the contamination component comes from `[truth]`:

```bash
python -m experiments.studies.linear_prior_contamination.train \
  --method oracle --contamination-weight 0.15 --seed 37
```

An explicit `--config` selects a different shared configuration. The planner's
`--kind policies` and `--kind oracles` options select subsets of the same study;
the default `--kind all` includes both.

`[evaluation].seed` supplies one fixed seed for every evaluation. Rollout and
contrast keys are split once and reused across all policies, training seeds,
objectives, and truth scenarios. The evaluator's `--seed` selects the training
checkpoints; it does not affect evaluation randomness. Selecting fewer scenarios
with `--weights` preserves their draws.

Reports contain the raw expected log score in nats and the separate relative
EIG gap reduction, with matched-trajectory bootstrap intervals. Scores have no
baseline subtraction. `metrics.npz` retains pointwise `log_scores` for robust
policies and `spce_utilities` for nominal, robust, uniform-random, and oracle
policies. The random policy independently samples a design from `[-1, 1]` at
every step, using the same true-DGP parameters, observation randomness, and
contrast bank as the trained policies. Its EIG gap reduction uses the same
nominal and oracle denominator. It requires no training and has no tempered
report or log-score entry.

For historical checkpoints, point `--checkpoint-root` at a bundle beneath
`experiments/artifacts/linear_prior_contamination/legacy/checkpoints/`. Reporting also accepts
historical evaluation directories containing `metrics.npz` and `summary.json`.
Historical evaluations retain their original oracle-trajectory log-report-gain
interpretation when re-rendered. Checkpoints predating objective metadata use
the historical Sibson convention.
