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
pip install -e ".[experiments]"    # experiments
pip install -e ".[test]" && pytest # tests
```

## Example

Train a robust design policy (alpha = 0.6) on the two-source location-finding problem:

```bash
python examples/rsac/bamdp_location_pooling.py \
    --seed 42 \
    --alpha 0.6 \
    --num-time-steps 10 \
    --exponent 2.0 \
    --noise-scale 0.5 \
    --num-belief-particles 1024 \
    --proposal-type custom-rwmh \
    --custom-rwmh-scale 0.35 \
    --num-mcmc-moves 3 \
    --ess-threshold 0.75 \
    --num-sim-envs 128 \
    --num-learning-epochs 1000 \
    --discount 0.9 \
    --policy-learning-rate 1e-4 \
    --critic-learning-rate 3e-4 \
    --entropy-init-mult 1.0 \
    --eval-every 1 \
    --runs-dir runs
```

Training metrics and the final policy are written to a timestamped folder under
`runs/`. `examples/rsac/` contains the same actor-critic on the CES preference,
linear (with particle or Kalman beliefs), cartpole and hyperbolic temporal
discounting models; `examples/mcmc/` demonstrates the particle belief updates and
`examples/proposal/` pretrains learned MCMC proposals for the cartpole model.

## Experiments

[`experiments/`](experiments/README.md) reproduces the paper:

| Study | Result |
|---|---|
| `studies/location_bias` | Source localization under sensor calibration bias |
| `studies/ces_contamination` | Preference elicitation under an extreme response style |
| `studies/mechanisms` | Contamination-sensitivity, pointwise-gain and design-selection figures |

A campaign trains, evaluates and reports one study from a frozen copy of the
source, locally or on Slurm:

```bash
python -m experiments.campaign prepare --study location_bias --campaign CAMPAIGN_DIR
python -m experiments.campaign train --campaign CAMPAIGN_DIR
python -m experiments.campaign evaluate --campaign CAMPAIGN_DIR
python -m experiments.campaign report --campaign CAMPAIGN_DIR
```

The diagnostic figures and the paper tables are regenerated with

```bash
python -m experiments.studies.mechanisms.contamination_sensitivity.plot --recompute
python -m experiments.studies.mechanisms.pointwise_gain.plot --recompute
python -m experiments.studies.mechanisms.design_selection.plot --recompute
python -m experiments.paper.reports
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
