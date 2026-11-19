# Robust Sequential Experimental Design

JAX implementation of robust sequential Bayesian experimental design. The objective is a robust, Sibson $\alpha$-mutual-information design criterion; policies are trained by two interchangeable routes:

- **Score climbing policy gradient** — nested SMC, following [Inside-Out SMC²](https://github.com/Sahel13/InsideOutSMC.jl), with the robust objective and policy-gradient optimization.
- **Risk-sensitive soft actor-critic** — an off-policy alternative over the same BA-MDP / MDP formulations.

Both share the same environment models and SMC/IBIS inference, and run over four interchangeable state representations:

- **belief** — an SMC particle posterior over the latent parameters.
- **pooling** — a permutation-invariant deep set over the history.
- **recurrent** — an R2D2-style GRU over the history.

## Installation

Install [JAX](https://github.com/jax-ml/jax?tab=readme-ov-file#installation) for the available hardware, then run

```bash
$ pip install -e .
```

## Examples

See `examples/`, organised by algorithm and model:

- `examples/smc/` — score climbing via nested SMC on the linear, location-finding, and cartpole models.
- `examples/rsac/` — risk-sensitive soft actor-critic on the same models and naming scheme.

For instance, to train a design policy on the linear BA-MDP with score climbing:

```bash
python examples/smc/linear/bamdp_linear_recurrent.py
```

or with the actor-critic on the location-finding BA-MDP:

```bash
python examples/rsac/location/bamdp_location_pooling.py
```

See [`experiments/README.md`](experiments/README.md) for experiment
configuration, cluster submission, monitoring, and result retrieval.
