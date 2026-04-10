# Robust Sequential Experimental Design

JAX implementation of robust sequential Bayesian experimental design using nested SMC and Sibson's $\alpha$-mutual information. Written by [Hany Abdulsamad](https://github.com/hanyas).

The method builds on [Inside-Out SMC$^2$](https://github.com/Sahel13/InsideOutSMC.jl) and extends it with a robust ($\alpha$-divergence) design objective and policy gradient optimization via score climbing.

## Installation

Install [JAX](https://github.com/jax-ml/jax?tab=readme-ov-file#installation) for the available hardware. Then run

```bash
$ pip install -e .
```

## Examples

See `examples/` for demonstrations. For instance, to train a policy on the linear pendulum BA-MDP:

```bash
python examples/smc_bamdp_linear.py
```

## Citation

```bib
@article{abdulsamad2025robust,
  title = {Robust Sequential Experimental Design},
  author = {Hany Abdulsamad and Sahel Iqbal},
  year = {2025},
}
```
