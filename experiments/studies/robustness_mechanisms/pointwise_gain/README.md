# Pointwise information gain

Figure 2 compares Bernoulli Sibson divergence and Arimoto entropy reduction against posterior probability. The accepted prior is 0.9, with alpha=0.2,0.5,0.8 and 100 plotted points per curve. `model.py` implements the gains and adaptive point selection; `pointwise_gain.tex` preserves the current paper styling.

Run `python3 -m experiments.studies.robustness_mechanisms.pointwise_gain.plot`; add `--recompute` to regenerate the numerical table. Default output: `experiments/artifacts/robustness_mechanisms/pointwise_gain/`.
