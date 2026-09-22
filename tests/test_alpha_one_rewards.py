"""Exact alpha=1 reward branches (their expected objective is Shannon EIG)."""

from __future__ import annotations

import jax.numpy as jnp

from robayesed.envs import create_linear_ssm
from robayesed.envs.rewards import expected_info_gain_increment
from robayesed.envs.rewards import kalman_expected_info_gain_increment
from robayesed.envs.rewards import kalman_robust_info_gain_increment
from robayesed.envs.rewards import robust_info_gain_increment
from robayesed.types import SMCBelief


def test_particle_robust_increment_uses_conditional_kl_at_alpha_one() -> None:
    weights = jnp.asarray([0.25, 0.75])
    belief = SMCBelief(
        particles=jnp.zeros((2, 1)),
        log_weights=jnp.log(weights),
        weights=weights,
        ancestors=jnp.arange(2),
        log_prior=jnp.zeros(2),
        cumulative_loglik=jnp.zeros(2),
    )
    log_likelihoods = jnp.asarray([-2.0, -0.1])

    expected = expected_info_gain_increment(belief, log_likelihoods)
    actual, log_potential = robust_info_gain_increment(1.0, belief, log_likelihoods)

    assert jnp.allclose(actual, expected)
    assert jnp.allclose(log_potential, 0.0)


def test_kalman_robust_increment_uses_conditional_mi_at_alpha_one() -> None:
    model = create_linear_ssm()
    belief = model.prior.to_belief()
    observation = jnp.asarray([0.1, -0.2])
    design = jnp.asarray([0.3])

    expected = kalman_expected_info_gain_increment(
        model.likelihood,
        belief,
        observation,
        design,
    )
    actual = kalman_robust_info_gain_increment(
        1.0,
        model.likelihood,
        model.prior,
        belief,
        jnp.asarray([0.2, 0.1]),
        observation,
        design,
    )

    assert jnp.allclose(actual, expected)
