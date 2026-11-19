# Location finding under calibration bias

Two unknown source locations form the four-dimensional latent parameter. A design
chooses a two-dimensional sensor position. The assumed observation has mean log
intensity and Gaussian noise; truth adds `truth.observation_bias` to that mean.
Positive, negative, and zero biases are supported. The prior, field, and noise
scale remain identical when comparing calibration settings.

Nominal and robust policies train on `[model]`; a learned oracle trains on
`[truth]`. Deployment uses raw observation/design histories. Its score uses the
true prior and likelihood, including for policies trained under the assumed
model. All policies within an evaluation share generating parameters, base
observation noise, and the contrast bank.

## Files and defaults

The completed 5,000-epoch campaign and its retained execution scripts are indexed
in [the artifact README](../../artifacts/location_calibration_bias/README.md).
Its frozen configurations and evaluation plans record the exact completed
experiment; the generic defaults below are not that campaign's manifest.

- `config.toml`: the recipe for **new** training: 5,000 epochs, Sibson,
  alpha=0.8,0.6,0.4,0.2 plus supplementary 0.25, horizon 10, and default truth bias -2.
- `study.py`, `likelihoods.py`: configuration, model construction and checkpoint compatibility.
- `train.py`: training, objective monitoring and checkpoints.
- `evaluate.py`: matched rollouts and finite-K true-model sPCE.
- `report.py`: configurable-bias reporting across training seeds and evaluation banks.

Artifacts use this layout:

```text
experiments/artifacts/location_calibration_bias/
    archive/      # frozen historical scripts, configurations, policies and results
    campaigns/    # new configurations, checkpoints, evaluations and reports
    figures/      # selected paper outputs
```

The historical comparison used 2,000 epochs and a cosine entropy coefficient.
Its 35 final policies, five training seeds (51–55), all five robust alphas
(including supplementary 0.25), controls, failed policies, checks and later
reanalysis are preserved. The archive has its own checksum manifest and
reproduction launcher. New reporting never defaults to those results.

## Entropy recipe recovered from the linear study

```toml
[entropy]
mode = "learned"
init_value = 0.2
learning_rate = 0.0001
decay_rate = 0.0007
```

The SAC entropy multiplier is learned with Adam. Its **target**, rather than the
multiplier itself, decreases by 0.0007 per completed learning epoch. Location has
two design coordinates, so the target starts at -2 and reaches approximately
-5.5 after 5,000 epochs. The default updates the actor and multiplier on every
critic update. Replay warm-up does not advance this schedule; optional critic
warm-up delays target decay. There is no final hold or actor-learning-rate
reduction. Logs include `entropy/value`, `entropy/target`, and measured action
entropy. The existing cosine/exponential coefficient schedules remain supported
for reproducing old configurations; they disable automatic entropy learning.

## Plan and train

IVI scheduling: use the `delta` partition only, with at most **six GPUs total**
for this study. Each training task uses one GPU. Lowering a live array throttle
leaves already-running tasks intact and limits subsequent starts.

Run commands from the repository root in the JAX environment. In this workspace
that interpreter is `/home/hany/.miniconda3/envs/rsed/bin/python`; activate `rsed`
or substitute that full path for `python` below.

Copy `config.toml` into a new campaign and set `truth.observation_bias`,
`experiment.objective`, and the intended `experiment.seeds` list. Keep that copy
fixed once training begins. The default single seed 51 is exploratory; it is not
an unused confirmation seed.

```sh
python -m experiments.plan --study location_calibration_bias \
  --campaign calibration_sweep --config PATH_TO_CAMPAIGN_CONFIG.toml \
  --output experiments/artifacts/location_calibration_bias/campaigns/calibration_sweep/manifest.json
```

This only enumerates tasks. The planner puts checkpoints inside
`campaigns/calibration_sweep/checkpoints/<seed>/<policy_id>/`.
For direct training of one policy:

```sh
python -m experiments.studies.location_calibration_bias.train \
  --config PATH_TO_CAMPAIGN_CONFIG.toml --seed 71 --policy-id nominal \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/calibration_sweep/checkpoints/71/nominal
```

`--bias VALUE` overrides truth bias, and consequently the oracle's training
model. Nominal/robust training models remain unchanged. `--epochs` explicitly
overrides the 5,000-epoch budget. The default saves only the final policy;
`checkpoint.every_epochs` enables intermediate snapshots. Objective monitoring
runs every 50 epochs and at the end, without entropy or slew bonuses. W&B and
JSONL monitoring use the same epoch axis. Existing output directories are refused.

For a bias sweep, train nominal/robust policies once per training seed. Train a
separate oracle for every nonzero bias that will have an oracle-regret comparison.
The configuration and saved training model must match each oracle's bias.

## Evaluate

Both the TOML truth setting and `--bias` are supported. For example, compare
saved nominal/robust policies at bias -1.5:

```sh
python -m experiments.studies.location_calibration_bias.evaluate \
  --config PATH_TO_CAMPAIGN_CONFIG.toml --seed 71 --bias -1.5 \
  --checkpoint-root experiments/artifacts/location_calibration_bias/campaigns/calibration_sweep \
  --policy-id nominal --policy-id robust_0p4 \
  --evaluation-seed 31001 --split fresh \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/calibration_sweep/evaluations/bias_neg1p5/seed_71/bank_31001
```

Add `--policy-id oracle --checkpoint oracle=PATH_TO_MATCHED_ORACLE` when that
oracle has been trained. Without `--policy-id`, all configured policies are
required. An oracle trained at -2 cannot serve as the matched oracle at -1.5.
`--control` uses the assumed model as truth and excludes the biased-model oracle;
it is mutually exclusive with `--bias`.

Use the same evaluation seeds, sizes and policy set across training seeds and
biases, including controls. Distinct bank seeds give independent evaluation
randomness. `--split fresh` requires an explicit seed different from the
exploratory default; it does not prove that a seed has never been inspected.
Historical seed 20260908 is already used. The example seeds above are placeholders
for a planned campaign, not an independence guarantee.

Deployment defaults to float64 with highest matrix multiplication precision;
actual settings are recorded in evaluation metadata. Training retains its normal
precision. Checkpoint loading validates the training budget, entropy settings,
architecture, inference settings, objective and training model. To reevaluate an
old policy, explicitly supply `archive/source/config.toml` and its archived
checkpoint directory. Changing deployment bias is allowed for nominal/robust
policies; changing their recorded training recipe is rejected.

## Report

Aggregate a complete grid of the declared training seeds and evaluation banks:

```sh
python -m experiments.studies.location_calibration_bias.report \
  --results-root experiments/artifacts/location_calibration_bias/campaigns/calibration_sweep \
  --expected-seeds 71 72 --expected-banks 31001 31002 \
  --bias -1.5 --bias 0 --bias 0.75 --require-oracle \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/calibration_sweep/reports/comparison
```

Omit `--bias` to include all saved biases. Omit `--require-oracle` for policy-only
comparisons. Missing or extra cells, incompatible recipes, changed checkpoints,
unpaired banks, and conflicting duplicate cohorts are rejected. Identical
repeated baselines are merged, never counted as extra training replicates.
Arimoto and Sibson robust policies are reported separately. Their alpha=1
nominal/oracle baselines may be shared: the two objectives coincide at alpha=1.
All other training settings and the oracle training model must still match.

`--evaluation-dir DIR [DIR ...]` selects explicit cohorts. A single cohort can
be reported without the two expected-seed lists, with a conditional trajectory
bootstrap. Aggregate reports require both lists. A report writes `summary.json`,
`summary.csv`, `cells.csv`, and `RESULTS.md` to a new directory.

Reports include mean sPCE, paired gain over nominal, and the gap to the learned
true-model oracle, in nats. Where matched controls exist, they also show the
increase in robust-versus-nominal gain under bias. Negative oracle gaps are
retained. Training seeds and banks receive equal weight; crossed bootstrap
intervals resample both axes. A single bank leaves intervals conditional on that
bank. Individual training-seed values remain in JSON and cell means in CSV.

These are finite-K sPCE comparisons, not certified EIG or localization regret.
Keep bank-size checks and clean controls alongside the primary results.

## Final-report log scores on the saved histories

`report_scores.py` evaluates the absolute final log density at the saved true
four-dimensional source parameter. It reuses the observations and designs in
`metrics.npz`; it neither reruns policies nor generates new trajectories. With
`L(theta)` the product of all ten **assumed-model** likelihood factors, the
normalized reports are proportional to:

- Log: `p(theta) L(theta)`;
- Sibson: `p(theta) L(theta)^alpha`;
- Arimoto: `p(theta)^alpha L(theta)^alpha`.

The source likelihood is nonlinear, so none of these is treated as a Gaussian
posterior. The Gaussian prior only provides an integration measure: the
normalized `p^beta` is exactly `N(mean, covariance/beta)`, with `beta=1` for
Log/Sibson and `beta=alpha` for Arimoto. The normalizer is the integral of the
actual `L^alpha` against that measure. Integration can use a broader Gaussian
scale-mixture proposal with exact importance weights. The true parameter is
used only in the scored numerator, never inserted into an integration bank.

Scrambled Sobol integration uses nested powers-of-two sample counts in float64.
The initial prior-sampling pilot failed convergence for nominal reports even
with 4,194,304 samples; its outputs are diagnostics, **not report results**.
The replacement pilot tests broader proposals and two independent scrambles.
The required tolerances are 0.01 nats for the change in mean score and 0.10 nats
for the 99th percentile of absolute pointwise changes. Failed validation blocks
the full campaign; unresolved integration in any cohort blocks its final report.

`report_score_campaign.py` freezes the source and plan, provides compact delta
arrays capped at six GPUs, and batches all banks/reports for one training seed
into each worker. The retained scope is ten training seeds, ten evaluation
seeds, 4,096 histories per cell, nominal plus both robust families at alpha
0.9 through 0.2. Alpha 0.1 is excluded because its training seeds are incomplete.

```sh
python -m experiments.studies.location_calibration_bias.report_score_campaign \
  prepare --campaign experiments/artifacts/location_calibration_bias/campaigns/NEW_NAME
```

Run the generated pilot array, then `pilot-check`, before submitting workers.
The `report` action requires all 1,700 report cells, verifies provenance and
paired true parameters, and computes crossed training-seed/evaluation-seed
bootstrap 95% intervals for absolute scores and gains over nominal. Each policy
uses its corresponding report on its own saved history: these gains combine
design and reporting effects, rather than isolating reporting on a fixed history.

## Lower-tail sPCE

`cvar_report.py` computes Sibson or Arimoto lower-tail CVaR from the retained per-trajectory
`spce_utilities`, with no rollout generation or new likelihood calculations.
It uses the same ten training seeds, ten evaluation banks, 4,096 trajectories
per bank, and 262,144 contrast-denominator terms as the mean-sPCE comparison.
The primary tail is 10%; 5% and 20% are reported as sensitivity checks. Nominal,
the selected objective at alpha 0.9 through 0.2, and the learned true-model oracle are included.

For each trained policy, its ten banks are pooled into 40,960 scores. The lowest
fraction is averaged, including fractional weight at the cutoff, and these
per-policy CVaRs are averaged across training seeds. Higher values are better;
negative scores are retained. Policy differences subtract separately computed
CVaRs, rather than taking the CVaR of paired score differences. Crossed bootstrap
resampling of training seeds and shared banks recomputes the pooled lower tail
inside every replicate. The 95% intervals are pointwise and do not adjust for
selecting alpha after inspecting the sweep.

```sh
python -m experiments.studies.location_calibration_bias.cvar_report \
  --objective arimoto \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/NEW_CVAR_REPORT
```

The script validates original artifact checksums, checkpoint identities, models,
paired parameters/noise, and reproduces the existing paper-table means. Duplicate
cohorts must have identical saved paths; their scores may differ only by eight
float64 machine epsilons in relative and absolute tolerance. Any such rounding
is recorded and the first verified score vector is retained. Outputs include the
compact score cube, bootstrap draws, source snapshots, provenance, checksums,
and `RESULTS.md`/`summary.json`.
Use `--objective sibson` for the corresponding Sibson analysis; the resampling
plan is identical for both objectives. The retained LaTeX table bundle is in
[`paper_results/tables`](../../artifacts/paper_results/tables/README.md).

## Validate and reproduce history

```sh
python -m pytest tests/test_location_calibration.py tests/test_entropy_schedule.py tests/test_training_schedule.py tests/test_crossed_statistics.py -q
python experiments/artifacts/location_calibration_bias/archive/reproduce.py \
  --output-dir /tmp/location_historical_report
```

The archive launcher verifies every preserved file and runs the frozen report
against its relocated inputs. `--mode audit` reproduces the later analysis into
a new external directory. See `archive/README.md`. Neither command trains a
policy or simulates new observations.
