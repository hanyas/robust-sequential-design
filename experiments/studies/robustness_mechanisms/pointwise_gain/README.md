# Pointwise gain

Supplementary figure: Sibson's and Arimoto's pointwise gains of a Bernoulli
posterior against its prior, as functions of the posterior probability. Sibson's
gain vanishes only at the prior; Arimoto's vanishes at the prior and its mirror
image and is negative in between. `config.json` holds the prior, alpha values and
point budget; `model.py` computes the gains and selects the plotted points;
`pointwise_gain.tex` is the TikZ style.

Run `python -m experiments.studies.robustness_mechanisms.pointwise_gain.plot`;
add `--recompute` to regenerate the table. Default output:
`experiments/artifacts/robustness_mechanisms/pointwise_gain/`.
