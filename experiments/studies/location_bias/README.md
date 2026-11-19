# Source localization under sensor calibration bias

Paper: Section "Amortized robust sequential design", Table `tab:localization-spce-cvar`,
and Appendix "Source localization".

Two unknown sources in two dimensions form the four-dimensional latent parameter,
with independent `N(0, 1)` priors per coordinate. A design chooses a sensor
position in `[-4, 4]^2`, and the scalar outcome is a noisy log-intensity
measurement with `sigma_x = 0.5`. The true process adds a fixed calibration bias
`truth.observation_bias = -2` to the mean log intensity; the assumed model omits
it. The prior, field and noise scale are otherwise identical.

Nominal (alpha = 1) and robust (Sibson or Arimoto, alpha 0.9 to 0.2)
policies train under the assumed model; the oracle trains under the true process.
All policies are evaluated under the true process with deterministic designs.

## Files

- `config.toml`: the paper recipe (5,000 epochs, ten training seeds, horizon 10,
  discount 0.99, learned entropy multiplier with a decaying target entropy, 512 IBIS
  particles, alpha 0.9 to 0.2 for both objectives; the paper tables show 0.8, 0.6,
  0.4 and 0.2) and its campaign of
  ten evaluation banks, 4,096 trajectories per bank and K = 262,144 contrastive samples.
- `likelihoods.py`: the calibration-biased likelihood.
- `study.py`: model construction, the deployment condition (`bias`) and trajectory
  diagnostics, including the true-model standardized residuals that pair banks.

## Run

```sh
python -m experiments.campaign prepare --study location_bias --campaign CAMPAIGN_DIR
python -m experiments.campaign submit --campaign CAMPAIGN_DIR
```

or run `train`, `evaluate` and `report` locally, as described in
[`experiments/README.md`](../../README.md#campaigns). Objective monitoring
(`eval/J_alpha`) runs every 50 epochs and at the end; deployment runs in float64.

## Paper campaign

The completed paper campaigns are merged into one gitignored campaign,
`experiments/artifacts/location_bias/campaigns/bias_neg2/`, in the layout of
`experiments.campaign`. It holds every completed checkpoint and one evaluation
bundle per objective, training seed and bank with every evaluated policy
(alpha 0.9 to 0.2, nominal and oracle). The original campaigns' configurations, sources,
reports and failed trainings are kept under `provenance/`, and `merge.json`
records how they were merged. Alpha 0.1, which did not complete for every seed,
is dropped.
