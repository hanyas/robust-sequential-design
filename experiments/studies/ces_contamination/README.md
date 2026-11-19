# Preference elicitation under extreme response style

Paper: Section "Amortized robust sequential design", Table `tab:ces-spce-cvar`,
and Appendix "Preference elicitation".

A design compares two baskets of three goods. Ten adaptive comparisons infer the
constant-elasticity-of-substitution (CES) exponent, three preference weights
(which sum to one) and the response sensitivity. The priors are
`rho = 0.01 + 0.99 Beta(1, 1)`, weights `~ Dirichlet(1, 1, 1)` and
`log u ~ N(1, 3^2)`. Designs specify six basket quantities in `[0.01, 100]`.

The assumed model generates a censored continuous rating in `(0, 1)` with
`tau = 0.005`. The true process uses the same noisy utility comparison but
always expresses the strongest preference (`truth.rating_num_levels = 2`, rounding
at 0.5 to the two endpoints). Nominal and robust policies train under the
continuous model; the oracle trains under the binary truth. All policies are
evaluated under the binary truth with deterministic designs.

## Files

- `config.toml`: the paper recipe (5,000 epochs, ten training seeds, horizon 10,
  discount 1.0, learned entropy multiplier with a decaying target entropy, 512 IBIS
  particles, alpha in {0.8, 0.6, 0.4, 0.2} for both objectives).
- `likelihoods.py`: continuous and rounded CES rating likelihoods.
- `study.py`: configuration, model construction, policy roles and checkpoint loading.
- `train.py`: training, objective monitoring and checkpoints.
- `evaluate.py`: matched deployment rollouts and true-likelihood finite-K sPCE.
- `report.py`: crossed training-seed/evaluation-bank sPCE statistics and oracle regret.
- `cvar_report.py`: lower-tail (CVaR-10%) sPCE regret from saved evaluations.
- `campaign.py`: frozen campaign preparation, compact Slurm training/evaluation
  arrays, and reporting.

## Campaign workflow

Run commands from the repository root in the JAX environment. Prepare on the
machine where the campaign will execute; manifests bind to absolute frozen paths.

```sh
python -m experiments.studies.ces_contamination.campaign prepare --campaign CAMPAIGN_DIR
python -m experiments.studies.ces_contamination.campaign check --campaign CAMPAIGN_DIR
python -m experiments.studies.ces_contamination.campaign submit --campaign CAMPAIGN_DIR --dry-run
```

Preparation writes objective-specific configurations, the training manifest,
evaluation plan, checkpoint mappings, a source snapshot, checksums and Slurm
launchers; it neither trains nor submits. The nominal and oracle policies
(alpha = 1) are shared by both objectives. `train_worker` and `evaluate_seed`
run one compact worker (`--index`), and `report` aggregates a finished campaign.

Every trained policy is evaluated on the ten fixed banks in `campaign.evaluation_seeds`
with 4,096 trajectories and K = 262,144 contrastive samples. Generating
parameters, observation noise and the contrast bank are shared across policies,
training seeds and objectives within a bank. Deployment runs in float64.

## Lower-tail sPCE

```sh
python -m experiments.studies.ces_contamination.cvar_report --objective sibson --output-dir OUT_DIR
python -m experiments.studies.ces_contamination.cvar_report --objective arimoto --output-dir OUT_DIR
```

For each trained policy the ten banks are pooled into 40,960 trajectory scores
before averaging the lowest 10%; the reported value averages these CVaRs across
training seeds, with 8,192 crossed bootstrap resamples over training seeds and
banks. `experiments/paper/tables.py` turns the reports into the paper table.

## Paper campaigns

The completed campaigns behind the paper are kept (gitignored) under
`experiments/artifacts/ces_contamination/campaigns/`, each with its frozen
configurations, sources, checkpoints and evaluations: `binary_sibson_20261004`,
`binary_sibson_replication_20261004`, `binary_full_spectrum_20261004`, and the
CVaR analyses `{sibson,arimoto}_spce_cvar_20261005`.
