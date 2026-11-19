# Source localization under sensor calibration bias

Paper: Section "Amortized robust sequential design", Table `tab:localization-spce-cvar`,
and Appendix "Source localization".

Two unknown sources in two dimensions form the four-dimensional latent parameter,
with independent `N(0, 1)` priors per coordinate. A design chooses a sensor
position in `[-4, 4]^2`, and the scalar outcome is a noisy log-intensity
measurement with `sigma_x = 0.5`. The true process adds a fixed calibration bias
`truth.observation_bias = -2` to the mean log intensity; the assumed model omits
it. The prior, field and noise scale are otherwise identical.

Nominal (alpha = 1) and robust (Sibson or Arimoto, alpha in {0.8, 0.6, 0.4, 0.2})
policies train under the assumed model; the oracle trains under the true process.
All policies are evaluated under the true process with deterministic designs.

## Files

- `config.toml`: the paper recipe (5,000 epochs, ten training seeds, horizon 10,
  learned entropy multiplier with a decaying target entropy, 512 IBIS particles).
  `experiment.objective` selects Sibson or Arimoto; the paper trains one campaign
  per objective, sharing the alpha = 1 nominal and oracle policies.
- `likelihoods.py`: the calibration-biased likelihood.
- `study.py`: configuration, model construction, policy roles and checkpoint loading.
- `train.py`: training, objective monitoring and checkpoints.
- `evaluate.py`: matched deployment rollouts and true-likelihood finite-K sPCE.
- `report.py`: crossed training-seed/evaluation-bank sPCE statistics and oracle regret.
- `cvar_report.py`: lower-tail (CVaR-10%) sPCE regret from saved evaluations.

## Plan and train

Run commands from the repository root in the JAX environment.

```sh
python -m experiments.plan --study location_calibration_bias \
  --campaign my_campaign --config PATH_TO_CAMPAIGN_CONFIG.toml \
  --output experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json
python -m experiments.run --manifest experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json --all
```

The planner only enumerates tasks; checkpoints go to
`campaigns/<campaign>/checkpoints/<seed>/<policy_id>/`. A single policy can also
be trained directly:

```sh
python -m experiments.studies.location_calibration_bias.train \
  --config PATH_TO_CAMPAIGN_CONFIG.toml --seed 101 --policy-id nominal \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/my_campaign/checkpoints/101/nominal
```

`--epochs` overrides the 5,000-epoch budget and `--bias` overrides the true bias
(and therefore the oracle's training model). Objective monitoring (`eval/J_alpha`)
runs every 50 epochs and at the end. Existing output directories are refused.

## Evaluate

```sh
python -m experiments.studies.location_calibration_bias.evaluate \
  --config PATH_TO_CAMPAIGN_CONFIG.toml --seed 101 \
  --checkpoint-root experiments/artifacts/location_calibration_bias/campaigns/my_campaign/checkpoints/101 \
  --evaluation-seed 10007 \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/my_campaign/evaluations/seed_101/bank_10007
```

The paper uses the ten evaluation banks listed in `config.toml`, 4,096 trajectories
per bank and K = 262,144 contrastive samples. Generating parameters, observation
noise and the contrast bank are shared across policies within a bank. Deployment
runs in float64. Checkpoint loading validates the training budget, entropy,
architecture, inference settings, objective and training model; `--control`
evaluates under the assumed model instead of the true process.

## Report

```sh
python -m experiments.studies.location_calibration_bias.report \
  --results-root experiments/artifacts/location_calibration_bias/campaigns/my_campaign \
  --expected-seeds 101 103 ... --expected-banks 10007 10009 ... --require-oracle \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/my_campaign/reports/main
python -m experiments.studies.location_calibration_bias.cvar_report --objective sibson \
  --output-dir experiments/artifacts/location_calibration_bias/campaigns/sibson_spce_cvar
```

`report.py` writes mean sPCE, paired gain over nominal and the oracle gap (regret)
with crossed bootstrap intervals over training seeds and evaluation banks.
`cvar_report.py` computes the lower 10% tail of the pooled trajectory sPCE
contributions per trained policy, averaged over training seeds, with the same
crossed bootstrap. `experiments/paper/tables.py` turns both into the paper table.

## Paper campaigns

The completed campaigns behind the paper are kept (gitignored) under
`experiments/artifacts/location_calibration_bias/campaigns/`, each with its frozen
configurations, sources, checkpoints and evaluations:
`bias_neg2_prime_seeds_20261003`, `bias_neg2_prime_seeds_replication_20261003`,
`bias_neg2_alpha_extension_20261004`, `bias_neg2_low_alpha_20261004`, and the
CVaR analyses `{sibson,arimoto}_spce_cvar_20261005`.
