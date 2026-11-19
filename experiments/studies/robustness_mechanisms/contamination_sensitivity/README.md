# Contamination sensitivity

Figure 1 combines location and variance rows, each with density snapshots, optimal-value changes, and report TV displacement. `config.json` contains the accepted sweeps, contamination weight, alpha values, and grids. `model.py` computes the mixtures and normalized reports directly; it has no dependency on a campaign export. `location_row.tex` and `variance_row.tex` preserve the current paper styling.

Run `python3 -m experiments.studies.robustness_mechanisms.contamination_sensitivity.plot`; add `--recompute` to regenerate the numerical tables. Default output: `experiments/artifacts/robustness_mechanisms/contamination_sensitivity/`.
