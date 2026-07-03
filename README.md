# Robust Sequential Experimental Design

JAX implementation of robust sequential Bayesian experimental design using nested SMC and Sibson's $\alpha$-mutual information. Written by [Hany Abdulsamad](https://github.com/hanyas).

The method builds on [Inside-Out SMC$^2$](https://github.com/Sahel13/InsideOutSMC.jl) and extends it with a robust ($\alpha$-divergence) design objective and policy gradient optimization via score climbing.

## Installation

Install [JAX](https://github.com/jax-ml/jax?tab=readme-ov-file#installation) for the available hardware. Then run

```bash
$ pip install -e .
```

## Examples

See `examples/` for demonstrations, organised by algorithm and model:

- `examples/smc/` — score climbing via nested SMC on the pendulum, location-finding, and cartpole BA-MDPs, one script per state representation (`belief` / `pooled` / `recurrent`).
- `examples/rsac/` — risk-sensitive soft actor-critic on the same models, same naming scheme.
- `examples/mcmc/` — standalone IBIS runs with RWMH / MALA rejuvenation kernels.
- `examples/diagnostics/` — probes of the learned components.

For instance, to train a design policy on the pendulum BA-MDP:

```bash
python examples/smc/pendulum/bamdp_pendulum_recurrent.py
```

or with the actor-critic on the location-finding BA-MDP:

```bash
python examples/rsac/location/bamdp_location_pooled.py
```
