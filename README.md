# Robust Bayes-Adaptive Experimental Design

JAX implementation of robust sequential experimental design under model
misspecification. Designs maximize Sibson or Arimoto $\alpha$-information gains,
which recover Shannon's expected information gain as $\alpha \to 1$. Sequential
design is cast as a risk-sensitive Bayes-adaptive MDP and amortized with a
risk-sensitive soft actor-critic: a permutation-invariant (deep-set) history
encoder feeds the policy and the critics, and particle beliefs (IBIS with MCMC
moves) simulate outcomes and estimate the information gains.

## Installation

Install [JAX](https://github.com/jax-ml/jax?tab=readme-ov-file#installation) for your hardware, then

```bash
pip install -e .                   # library
pip install -e ".[experiments]"    # paper experiments (SciPy, Weights & Biases)
pip install -e ".[test]" && pytest # tests
```

## Example

Train a robust design policy (alpha = 0.6) on the two-source location-finding problem:

```bash
python examples/rsac/location/bamdp_location_pooling.py \
    --alpha 0.6 --num-time-steps 10 --proposal-type custom-rwmh --num-learning-epochs 1000
```

Training metrics and the final policy are written to a timestamped folder under
`runs/`. `examples/rsac/` contains the same actor-critic on the CES preference,
linear (with particle or Kalman beliefs), cartpole and hyperbolic temporal
discounting models; `examples/mcmc/` demonstrates the particle belief updates.

## Experiments

[`experiments/`](experiments/README.md) reproduces the paper:

| Study | Result |
|---|---|
| `studies/location_calibration_bias` | Source localization under sensor calibration bias |
| `studies/ces_contamination` | Preference elicitation under an extreme response style |
| `studies/robustness_mechanisms` | Contamination-sensitivity and design-selection figures |
| `paper/tables.py` | Regret tables (sPCE and CVaR-10%) from the completed campaigns |

Training runs are planned into a manifest and executed locally or on Slurm:

```bash
python -m experiments.plan --study location_calibration_bias --campaign my_campaign \
    --output experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json
python -m experiments.run \
    --manifest experiments/artifacts/location_calibration_bias/campaigns/my_campaign/manifest.json --all
```

Evaluation and reporting commands are in each study's README. The diagnostic
figures and the paper tables are regenerated with

```bash
python -m experiments.studies.robustness_mechanisms.contamination_sensitivity.plot --recompute
python -m experiments.studies.robustness_mechanisms.design_selection.plot --recompute
python -m experiments.paper.tables
```

## Citation

```bibtex
@misc{abdulsamad2026robust,
  title  = {Robust Bayes-Adaptive Experimental Design},
  author = {Abdulsamad, Hany and Iqbal, Sahel and Naesseth, Christian A.},
  year   = {2026},
}
```

## License

[MIT](LICENSE)
