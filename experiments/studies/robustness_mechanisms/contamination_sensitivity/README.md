# Contamination sensitivity

The paper's contamination-sensitivity figure: density snapshots, the change in
optimal score value, and the total-variation displacement of the optimal report
as a contaminating component moves away from the nominal belief. `config.json`
holds the sweep, contamination weight, alpha values and grid; `model.py` computes
the mixtures and normalized reports directly; `location_row.tex` is the paper's
TikZ styling.

Run `python -m experiments.studies.robustness_mechanisms.contamination_sensitivity.plot`;
add `--recompute` to regenerate the numerical tables. Default output:
`experiments/artifacts/robustness_mechanisms/contamination_sensitivity/`.
