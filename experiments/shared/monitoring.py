"""Objective monitoring shared by the study training runners."""

import jax.numpy as jnp


def objective_value(returns, log_evidence, alpha: float):
    """Compute the entropy-free monitoring objective, including its alpha-one limit."""
    return jnp.mean(returns) if alpha == 1.0 else log_evidence / ((alpha - 1.0) / alpha)
