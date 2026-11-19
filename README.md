# Robust Sequential Experimental Design

JAX implementation of robust sequential Bayesian experimental design via scoring
rules. Design policies maximize Sibson or Arimoto $\alpha$-mutual-information
objectives, which recover the expected information gain as $\alpha \to 1$.

Policies are amortized with a **risk-sensitive soft actor-critic** on the
Bayes-adaptive MDP: a permutation-invariant deep-set (pooling) encoder over the
observed history feeds both the Gaussian policy and an ensemble of Q-critics.
Outcomes and stage rewards are simulated with iterated batch importance sampling
(IBIS) over ordinary and tilted particle beliefs, rejuvenated by MCMC moves
(random-walk, MALA or independent Metropolis-Hastings, optionally with a learned
proposal); linear-Gaussian models also admit closed-form Kalman beliefs.

## Installation

Install [JAX](https://github.com/jax-ml/jax?tab=readme-ov-file#installation) for the available hardware, then run

```bash
$ pip install -e .                    # library
$ pip install -e ".[experiments]"     # paper experiments (SciPy, Weights & Biases)
```

## Examples

`examples/rsac/` trains pooling actor-critic policies on the location-finding,
CES (elasticity), linear, cartpole and hyperbolic temporal discounting models,
for instance:

```bash
python examples/rsac/location/bamdp_location_pooling.py
```

`examples/mcmc/` exercises IBIS with random-walk and MALA moves on the linear
model, and `examples/smc/cartpole/` pretrains learned MCMC proposals.

## Paper experiments

[`experiments/`](experiments/README.md) contains the studies behind the paper:
source localization under sensor calibration bias, preference elicitation under
an extreme response style, the diagnostic contamination-sensitivity and
design-selection figures, and the script that builds the result tables.
