# Design selection

The sole retained model has two common and eight rare states, with total prior mass 0.75 and 0.25. The prior and ten test success-rate pairs in `config.json` are fixed across alpha. Each outcome identifies the exact state or reports one unresolved symbol, whose Bayes update remains part of the calculation.

`model.py` computes Log, Sibson and Arimoto information from the complete channel matrices, checks the independent posterior-gain representation, and compares with a two-group analytic reduction. The success rates are a constructed illustrative menu, not an empirical benchmark.

`values.csv` contains all ten designs at 91 alpha values. Both plots use this same table:

- `progression.pdf/png`: preferred designs, markers at every 0.1, light gray above Arimoto and dark gray below Sibson.
- `spectrum.pdf/png`: objective curves at alpha=0.1,...,0.9, with stars at maxima.

At alpha=0.2,0.5,0.8, Sibson selects 1,3,5 and Arimoto selects 10,9,7. Log selects 6 throughout. At 0.9 all three select 6. The winning gaps are modest and become smaller near switching points; per-alpha gaps are retained in `validation.json`.

Run `python3 -m experiments.studies.robustness_mechanisms.design_selection.plot`; add `--recompute` to recalculate values and checks. Default output: `experiments/artifacts/robustness_mechanisms/design_selection/`.
