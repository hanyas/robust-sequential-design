# Design selection

The paper's design-selection figure. The latent state has two common values
(prior mass 3/8 each) and eight rare values (1/32 each). Each test identifies the
exact state with a group-specific success rate or returns one unresolved outcome,
whose Bayes update remains part of the calculation. The paper uses tests
{1, 4, 6, 8, 10} of the ten-test menu in `config.json`, relabelled 1 to 5.

`model.py` computes the Log (Shannon), Sibson and Arimoto values from the complete
channel matrices, checks them against an independent posterior-gain representation
and a two-group analytic reduction, and locates each change of the selected design
by root finding. `design_selection.csv` lists the selected designs at
alpha = 0, 0.1, ..., 1; its `*_display` columns place each switch at its exact
crossing rounded to the nearest tenth, as drawn in the paper. `validation.json`
records the exact switch points.

Run `python -m experiments.studies.robustness_mechanisms.design_selection.plot`;
add `--recompute` to regenerate the table. Default output:
`experiments/artifacts/robustness_mechanisms/design_selection/`.
