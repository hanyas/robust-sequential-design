# CES preference elicitation under binary-response misspecification

A design compares two baskets of three goods. Ten adaptive comparisons infer the
CES exponent, three preference weights (which sum to one), and response sensitivity:
five stored coordinates, four free parameters. The prior is unchanged from the
archived experiment: rho = 0.01 + 0.99 Beta(1,1), weights ~ Dirichlet(1,1,1), and
log sensitivity ~ N(1,3²). Designs specify six basket quantities in [0.01,100].

The assumed likelihood generates a censored continuous rating in (0,1). Binary
truth rounds it at 0.5 to the two endpoint representatives; it changes neither
the utility nor the prior. Nominal and robust policies train under the continuous
model; the oracle trains under binary truth. Both models use tau=0.005. The binary
response probability is independent of response sensitivity because the logit
mean and standard deviation scale together. The learned oracle is a reference
policy, not a certified optimum.

## Active files and archived work

- `config.toml`: the complete new-campaign recipe.
- `study.py`, `likelihoods.py`, `priors.py`: models, entropy settings, policy roles,
  and checkpoint compatibility.
- `train.py`: training, W&B, checkpoints and learning curves.
- `evaluate.py`: paired deployment trajectories and true-likelihood sPCE.
- `report.py`: crossed training-seed/evaluation-bank statistics and regret.
- `rescore.py`: nested contrast-bank checks on already saved trajectories.
- `campaign.py`: frozen preparation, compact training/evaluation arrays, and reporting.

Artifacts have three top-level directories:

```text
experiments/artifacts/ces_contamination/
  archive/     # old discovery campaigns, scripts, configurations and results
  campaigns/   # new frozen campaigns and numerical checks
  figures/     # selected publication outputs
```

Everything formerly in `discovery-20260930/` is under
`archive/discovery-20260930/`, including abandoned candidates and failed runs.
The old active study is preserved in `archive/source/`. Old screening, validation
and plotting runners no longer live in the active study. Archive checksums cover
all preserved files; historical metadata is unchanged, including absolute paths.
See the [archive index](../../artifacts/ces_contamination/archive/README.md).

## Training recipe

All scientific training settings are retained from the archived binary experiment:
5,000 epochs, 64 parallel environments, horizon 10, discount **1.0**, 32 updates
per epoch, batch size 512, replay capacity 20,000, and 512 belief particles with
three MCMC moves. The network widths, learning rates, gradient clipping, monitoring
cadence (250 epochs, 128 histories) and checkpoint cadence (500 epochs) are unchanged.
W&B is online, with one campaign group and objective/seed-specific run names.

Only the entropy recipe changes:

```toml
[entropy]
mode = "learned"
init_value = 0.2
learning_rate = 0.0001
decay_rate = 0.0007
```

This matches the location learning schedule and initial coefficient of 0.2:
learn the SAC multiplier with Adam and decrease its target by 0.0007 per learning epoch.
CES has six design coordinates, so its
target starts at **−6** and reaches approximately **−9.5** after 5,000 epochs.
The old cosine/exponential coefficient schedules remain loadable for archived
policies. A new entropy recipe cannot be substituted when evaluating an old actor.

The default campaign uses ten prime training seeds:
`101,103,107,109,113,127,131,137,139,149`. Both Sibson and Arimoto use
alpha=0.1,0.2,…,0.9. There are **200 fresh training runs**: ten nominal, ten oracle,
and 90 robust runs per objective. Nominal and oracle are shared across objectives
because the objectives coincide at alpha=1; every other training setting must match.
There are no automatic seed exclusions, including at alpha=0.1.

## Paired evaluation

Every trained policy is evaluated on each of ten fixed seeds:
`10007,10009,10037,10039,10061,10067,10069,10079,10091,10093`.
Each bank uses **4,096 outer trajectories** and **262,144 denominator terms**
(the generating parameter plus 262,143 true-prior contrasts). These are
contrastive samples, not regularization samples or training belief particles.

Deployment uses deterministic mean actions and raw histories. The true prior
and likelihood score every policy. Float64 and highest matrix-multiplication
precision are required. Within an evaluation bank, generating parameters,
observation random numbers and contrast parameters are shared across policies,
training seeds and objectives. Distinct banks use
independent random keys. The full protocol is 10 training seeds × 10 evaluation
banks for each policy, with equally weighted cells.

All nominal, robust and oracle policies are evaluated under the same binary truth.
Campaigns use `conditions = ["binary"]`; clean continuous controls are disabled.
Previously completed controls remain available as historical artifacts. Outputs
retain trajectories, contrasts, ceiling fractions, checkpoint hashes and numerical
settings. Standalone reports also select binary truth by default.

Reporting gives mean finite-K sPCE, paired gain over nominal, regret to the learned
oracle and descriptive oracle-gap recovery. Confidence intervals use
8,192 paired bootstrap draws resampling both training seeds and banks. Missing
cells, failed policies, changed checkpoints and incompatible training recipes
are errors. Negative regret and recovery outside [0,1] are retained.
Shared rollout keys and contrast banks must match exactly. Float64 generating
parameters may differ by at most four machine epsilons relatively (zero absolute
tolerance) across separate executions; any accepted rounding difference is
recorded in the report's input provenance. Saved samples are never changed.

## Contrast-bank size

Archived binary scores are about 3–6 nats. Their million-to-four-million bank
check changed the robust advantage by less than 0.0001 nat, with no ceiling hits.
The new default 262,144 matches location's actual setting (often called “200k”);
its log ceiling is 12.477 nats. A separate nested check against 1,048,576 is saved in
`campaigns/contrast_bank_check/`: the binary paired advantage changes by only
0.000842 nat (0.810789 to 0.811632); the oracle gap changes by 0.001027 nat.

Previously computed continuous controls were more bank limited and are no longer
part of the evaluation campaign. Low ceiling-hit frequency alone does not prove convergence.
Retain bank checks when interpreting new policies, especially the learned oracle.
To check a saved evaluation without generating new paths:

```sh
python -m experiments.studies.ces_contamination.rescore \
  --evaluation-dir PATH_TO_SAVED_EVALUATION --output-dir NEW_CHECK_DIRECTORY \
  --bank-seed 20261023 --bank-sizes 262144 1048576
```

## Prepare and launch

Prepare on the machine where the campaign will execute; manifests intentionally
bind to absolute frozen paths. Preparation does not train or submit jobs.

```sh
python -m experiments.studies.ces_contamination.campaign prepare \
  --campaign experiments/artifacts/ces_contamination/campaigns/binary_response
```

Set `campaign.objectives = ["sibson"]` for a Sibson-only run (or `["arimoto"]` for Arimoto only).

To extend an existing campaign with different alpha lists for each objective, add
the following to a config copy:

```toml
[campaign.alphas_by_objective]
sibson = [0.9, 0.7, 0.5, 0.3, 0.1]
arimoto = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
```

Pass `--reuse-baselines-from PREVIOUS_CAMPAIGN` to `prepare` once for each source
campaign. Together the sources must cover nominal and oracle for every requested
training seed, with identical training settings. The saved baseline task records
are checksum protected, and their final checkpoints are verified before evaluation.
Baseline training may still be queued when preparing the extension; use
`submit --after-job PREVIOUS_EVALUATION_JOB` to order the campaigns. With ten seeds,
the alpha lists above require **140 new robust policies**, reusing 20 baselines.
The new evaluation and report cover the selected alphas for each objective; the
earlier Sibson results remain in their original campaigns.

This writes objective-specific configs, a training manifest, evaluation plan,
checkpoint mappings, source snapshot, checksums and three Slurm launchers. To
change alphas or seed lists, edit a config copy and pass `--config` when preparing
a new directory. Prepared campaign files are checksum protected. The October 4
binary-only evaluation amendment preserves the original plans and checksums in
each campaign's `revisions/20261004_binary_only/` directory; training settings and
completed outputs are unchanged.

On IVI, use `/home/habduls/.miniconda3/envs/rsed-cuda12/bin/python`. The prepared
campaign's README contains its exact launch command. For a submission preview:

```sh
python -m experiments.studies.ces_contamination.campaign submit \
  --campaign PATH_TO_PREPARED_CAMPAIGN --dry-run
```

Add `--after-job JOB_ID` to require a previous evaluation to finish successfully before
any training starts; this overrides immediate use of free GPU slots.

Omitting `--dry-run` submits the entire chain: **six GPU training workers** in one or two compact arrays,
one evaluation task per training seed, and one CPU reporting job. Training packs two
processes per GPU. Each evaluation task handles one training seed and all ten
banks and the configured objectives, under binary truth only. At most six tasks each requesting
one GPU run concurrently, only in **delta**. Existing running and pending GPU requests are counted before submission. Workers
that fit under the six-GPU total can start immediately; the remaining workers
wait for existing jobs to finish. Evaluation waits for every training worker. Evaluation requires all
training workers to succeed; reporting requires all evaluations to succeed.
No monitoring jobs or polling loops are installed.

The October 5 full-spectrum recovery explicitly abandons nine failed alpha=0.1
training tasks in `evaluation_plan.json`. Evaluation skips only the listed
objective/seed/policy cells, and all other policies retain all ten training seeds.
The main report excludes alpha=0.1; completed alpha=0.1 policies are reported under
`reports/<objective>/partial/robust_0p1/` using only their matching nominal/oracle
seeds and all ten evaluation banks. These partial results are conditional on
successful training. This is an explicit campaign amendment, not automatic
exclusion of failed seeds. Original plans, source and checksums are retained in
`revisions/20261005_available_policies/`.

The workflow verifies and skips completed outputs on explicit worker retries.
Incomplete directories are refused and must be inspected/archived before retry;
it never silently drops a missing seed or overwrites a partial run. A submission
record prevents accidentally submitting the same campaign twice.

For a local execution-plan check:

```sh
python -m experiments.studies.ces_contamination.campaign check --campaign CAMPAIGN
python -m experiments.studies.ces_contamination.campaign train_worker --campaign CAMPAIGN --index 0 --dry-run
python -m experiments.studies.ces_contamination.campaign evaluate_seed --campaign CAMPAIGN --index 0 --dry-run
python -m pytest tests/test_ces_campaign.py tests/test_ces_precision_contamination.py tests/test_elasticity_prior_support.py -q
```

## Final-report log scores on retained trajectories

`report_scores.py` evaluates the normalized final report at the saved true CES
parameter using the full nominal continuous-response likelihood on the original
binary-response histories. No policies or trajectories are rerun. With prior
`p` and nominal path likelihood `L`, the reports are proportional to `p L`
(Log), `p L^alpha` (Sibson), and `p^alpha L^alpha` (Arimoto).

Report densities use the original free coordinates `(rho, w1, w2, u)`, with
`w3=1-w1-w2`. The normalized powered prior is available analytically: Beta and
Dirichlet concentrations become `1+beta*(concentration-1)`, and the log-normal
component has log mean `mu+(1/beta-1)*sigma^2` and log variance `sigma^2/beta`.
Here `beta=1` for Log/Sibson and `beta=alpha` for Arimoto. The shift in log mean
is necessary because the density is powered relative to `du`, including the
log-normal Jacobian. Powering a Gaussian density in `log(u)` would be a different
report. In particular, low-alpha Arimoto reports can substantially shift mass
toward large sensitivity values; the evaluation retains this effect.

Four-dimensional scrambled Sobol banks are transformed into the powered
product prior. The full nonlinear likelihood is integrated without a Gaussian
posterior approximation or inclusion of the true parameter in the bank.
Eight pilot cases use two independent scrambles and nested sample counts
262,144, 1,048,576, and 4,194,304. A CPU validation job gates the full campaign:
mean changes must be at most 0.01 nats, and the 99th percentile of absolute
pointwise changes at most 0.10 nats, including independent-scramble comparisons.
Production starts with 262,144 versus 1,048,576 integration points and increases
the bank up to 16,777,216 if needed. An unresolved cohort blocks the final report.

`report_score_campaign.py` freezes source, input identities, and the recipe.
It evaluates nominal and both objectives at alpha 0.9 through 0.2 across ten
training seeds and ten evaluation seeds, with 4,096 histories per cell: 1,700
report cells. The incomplete alpha 0.1 sets and clean controls are excluded.
Both the absolute score and paired improvement over nominal receive pointwise
95% crossed-bootstrap intervals. The unchanged-prior baseline and paired gains
over it are retained too. Differences combine design and report effects because
each policy uses its associated report on its own history.

Prepare a new campaign, upload it to IVI, then submit from its frozen source:

```sh
python -m experiments.studies.ces_contamination.report_score_campaign prepare \
  --campaign experiments/artifacts/ces_contamination/campaigns/NEW_REPORT_SCORES
python -m experiments.studies.ces_contamination.report_score_campaign submit \
  --campaign /home/habduls/robust-sequential-design/experiments/artifacts/ces_contamination/campaigns/NEW_REPORT_SCORES
```

The gated Slurm chain uses compact pilot and production arrays, delta only,
with at most six GPUs. One production task handles all ten evaluation banks
and all reports for a training seed. Existing GPU jobs are completed before
this chain starts. Failed dependencies cancel downstream jobs rather than
leaving unusable pending jobs. No recurring monitoring is installed.

```sh
python -m pytest tests/test_ces_report_scores.py -q
```

## Lower-tail sPCE on retained trajectories

`cvar_report.py` computes the same lower-tail CVaR as the location study, using
the shared numerical and crossed-bootstrap implementations. It reads only
completed binary-response evaluations, with nominal, learned oracle, and alpha
0.9 through 0.2. The clean controls and incomplete alpha 0.1 training sets are
excluded. No new trajectories are generated.

```sh
python -m experiments.studies.ces_contamination.cvar_report \
  --objective sibson --output-dir /tmp/ces_sibson_cvar
python -m experiments.studies.ces_contamination.cvar_report \
  --objective arimoto --output-dir /tmp/ces_arimoto_cvar
```

For each trained policy, ten evaluation banks are pooled into 40,960 trajectory
scores before taking the lowest 10% average. The reported value averages these
CVaRs across ten training seeds. Lowest-5% and lowest-20% averages provide
sensitivity checks. Every one of the 8,192 crossed bootstrap resamples recomputes
tail membership; gains subtract separately computed policy CVaRs. Confidence
intervals are pointwise 95% intervals and do not adjust for choosing alpha.

All source checksums, models, checkpoints, rollout keys, contrasts, and shared
parameters are validated. Reused baseline paths must match exactly. Duplicate
score vectors allow only float64 reduction rounding; when the already-validated
prior draws differ by at most four relative machine epsilons, an absolute score
tolerance of 1e-10 nats allows amplification by the narrow CES likelihood. The
largest observed difference is 1.65e-11 nats. These differences are recorded and
the first saved baseline is retained. Means and their intervals reproduce the
earlier performance tables to 1e-12.

Reports retain the compact pointwise score cube, bootstrap draws, frozen analysis
source and provenance. The two CES LaTeX tables join the localization tables in
[`paper_results/tables`](../../artifacts/paper_results/tables/README.md).
