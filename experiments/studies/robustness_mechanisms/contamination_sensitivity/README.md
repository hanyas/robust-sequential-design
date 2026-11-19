# Contamination sensitivity

Density snapshots, the change in optimal score value, and the total-variation
displacement of the optimal report as a contaminating component of the belief
moves away from the nominal belief (location row, the paper's figure) or widens
around a fixed location (variance row, supplementary). `config.json` holds both
sweeps, the contamination weight, alpha values and grid; `model.py` computes the
mixtures and normalized reports directly; `location_row.tex` and `variance_row.tex`
are the TikZ styles.

Run `python -m experiments.studies.robustness_mechanisms.contamination_sensitivity.plot`;
add `--recompute` to regenerate the numerical tables. Default output:
`experiments/artifacts/robustness_mechanisms/contamination_sensitivity/`.
