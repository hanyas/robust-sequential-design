# Linear prior contamination

Current saved campaigns are organized under
[`experiments/artifacts/linear_prior_contamination`](../../artifacts/linear_prior_contamination/README.md):
`shared/policies/` holds nominal-trained policies, while `mean_shift/` and
`wide_prior/` each hold their own oracles and 50-step evaluations. The artifact
index records coverage, seed exclusions and the preserved wide-prior setting
with a 9.45% oracle–nominal gap relative to nominal.

The nominal and robust policies use the nominal Gaussian prior. Oracle policies
train on the contaminated Gaussian-mixture prior. All roles use IBIS with the
same particle count and rejuvenation settings. Deployment trajectories use the
true mixture prior. The current reporting metric is deterministic 50-step sPCE
with K=262,144, 4,096 trajectories and ten shared evaluation seeds. The brief
closed-form information-gain evaluation is a superseded diagnostic.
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
checkpoints selected for evaluation. Each robust policy's reporting density uses
its trained alpha and objective; there is no independent reporting-alpha sweep.
This reporting score is separate from the common true-DGP Shannon EIG score.
Planning, training, and evaluation all default to `config.toml`. Historical
checkpoint metadata keeps its established format. Archived nominal/robust
policies used Kalman inference; the shared IBIS setup applies to new training.

The default recipe trains each policy from scratch with 256 IBIS particles and
a constant actor learning rate of `1e-4`. Actor and entropy updates run on every
critic update. Optional `[training].num_critic_warmup_epochs` (default `0`) delays
actor and entropy updates; `policy_update_interval` (default `1`) sets the number
of critic updates per actor and entropy update.

The entropy multiplier starts at `0.2` and is learned with Adam at `1e-4`.
With the default update timing, its target starts at `-1` and decreases by
`0.0007` each epoch throughout training, reaching approximately `-2.75` after
2500 epochs. There is no final learning-rate reduction or entropy-target hold.

Monitoring evaluates the stochastic policy every 50 epochs and at the final
epoch, using 256 trajectories, the training prior, and the current alpha and
objective. Its random key is fixed at `seed + 10000` for the run. Monitoring has
no entropy bonus or slew penalty; the slew penalty applies only during training.
Only the final actor is saved as `policy.pkl`. Evaluation scores are recorded in
`results.json` and `events.jsonl` and do not select or replace the saved actor.

The wide-prior oracle collection now contains 25 training seeds at each weight
0.15, 0.25 and 0.35. The existing coverage campaign also requests 25 seeds for
nominal, Sibson 0.9 and Sibson 0.8 as their training expansion finishes. Other
families retain their ten trained seeds. Evaluation reuses existing cells and
requires every configured policy before evaluating a case; missing seeds are
not silently omitted. The original ten evaluation seeds remain unchanged.

```bash
python experiments/artifacts/linear_prior_contamination/wide_prior/evaluate.py --list
```

The following manual workflow uses the contrastive evaluator and its
reporting-distribution scores:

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
