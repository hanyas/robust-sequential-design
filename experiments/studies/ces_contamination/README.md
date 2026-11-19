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
  particles, alpha 0.9 to 0.2 for both objectives; the paper tables show 0.8, 0.6,
  0.4 and 0.2) and its campaign of
  ten evaluation banks, 4,096 trajectories per bank and K = 262,144 contrastive samples.
- `study.py`: model construction from `robayesed.envs.models.ces` (continuous or
  rounded ratings), the deployment condition (`binary`) and basket
  and censoring diagnostics.

## Run

```sh
python -m experiments.campaign prepare --study ces_contamination --campaign CAMPAIGN_DIR
python -m experiments.campaign submit --campaign CAMPAIGN_DIR
```

or run `train`, `evaluate` and `report` locally, as described in
[`experiments/README.md`](../../README.md#campaigns). Objective monitoring
(`eval/J_alpha`) runs every 250 epochs and at the end; deployment runs in float64.

## Paper campaign

The completed paper campaigns are merged into one gitignored campaign,
`experiments/artifacts/ces_contamination/campaigns/binary/`, in the layout of
`experiments.campaign`. It holds every completed checkpoint and one evaluation
bundle per objective, training seed and bank with every evaluated policy
(alpha 0.9 to 0.2, nominal and oracle). The original campaigns' configurations, sources,
reports and failed trainings are kept under `provenance/`, and `merge.json`
records how they were merged. Alpha 0.1, which did not complete for every seed,
is dropped.
