"""Numerical tempered-report scores on fixed paths and independent priors."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.evaluation import estimate_log_report_gains_from_trajectories


class BernoulliLikelihood(NamedTuple):
    obs_dim: int = 1
    param_dim: int = 1
    design_dim: int = 1

    def init(self, rng_key):
        return jnp.zeros(self.obs_dim)

    def sample(self, rng_key, theta, observations, design):
        return jax.random.bernoulli(rng_key, theta[0], shape=(self.obs_dim,)).astype(float)

    def log_prob(self, next_observations, theta, observations, design):
        return jnp.where(next_observations[0] == 1, jnp.log(theta[0]), jnp.log1p(-theta[0]))


@pytest.mark.parametrize("trajectory_batch, parameter_batch", [(1, 1), (2, 3), (8, 16)])
def test_report_gains_match_exact_discrete_prior(trajectory_batch, parameter_batch):
    # Equal bank weights represent prior masses 3/4 and 1/4, which must
    # remain untempered. This prior makes the normalizers exactly known.
    bank = jnp.array([[0.1], [0.1], [0.1], [0.8]])
    true = jnp.array([[0.8], [0.1], [0.8]])
    outcomes = np.array([[1, 1], [0, 0], [1, 0]])
    observations = jnp.asarray(np.concatenate([np.zeros((3, 1)), outcomes], axis=1)[..., None])
    designs = jnp.zeros((3, 2, 1))
    alphas = (1.0, 0.9, 0.5)
    gains = estimate_log_report_gains_from_trajectories(
        BernoulliLikelihood(),
        true,
        observations,
        designs,
        bank,
        alphas=alphas,
        trajectory_batch_size=trajectory_batch,
        parameter_batch_size=parameter_batch,
    )
    expected = []
    for alpha in alphas:
        row = []
        for theta, choices in zip(np.asarray(true[:, 0]), outcomes):
            successes = sum(choices)
            failures = len(choices) - successes
            mass = 0.75 if theta < 0.5 else 0.25
            path_probability = float(theta) ** successes * (1.0 - float(theta)) ** failures
            component_probabilities = [p**successes * (1 - p) ** failures for p in (0.1, 0.8)]
            evidence = sum(w * p for w, p in zip((0.75, 0.25), component_probabilities))
            tempered_evidence = sum(w * p**alpha for w, p in zip((0.75, 0.25), component_probabilities))
            ordinary_score = math.log(mass) + math.log(path_probability) - math.log(evidence)
            tempered_score = math.log(mass) + alpha * math.log(path_probability) - math.log(tempered_evidence)
            row.append(tempered_score - ordinary_score)
        expected.append(row)
    np.testing.assert_allclose(gains, expected, atol=2e-6)
    np.testing.assert_array_equal(gains[0], np.zeros(3))


def test_report_normalizers_do_not_insert_the_true_parameter():
    likelihood = BernoulliLikelihood()
    observations = jnp.array([[[0.0], [1.0]]])
    designs = jnp.zeros((1, 1, 1))
    bank = jnp.array([[0.1], [0.3]])
    scores = []
    for theta in (0.2, 0.9):
        gain = estimate_log_report_gains_from_trajectories(
            likelihood,
            jnp.array([[theta]]),
            observations,
            designs,
            bank,
            alphas=(0.5,),
        )
        # Removing the numerator term must yield the same normalizer ratio.
        scores.append(float(gain[0, 0]) + 0.5 * math.log(theta))
    np.testing.assert_allclose(scores[0], scores[1], atol=1e-6)


@pytest.mark.parametrize("alphas", [(), (0.0,), (-0.1,), (math.nan,), (math.inf,)])
def test_report_estimator_rejects_invalid_alphas(alphas):
    with pytest.raises(ValueError, match="alphas"):
        estimate_log_report_gains_from_trajectories(
            BernoulliLikelihood(),
            jnp.array([[0.5]]),
            jnp.zeros((1, 2, 1)),
            jnp.zeros((1, 1, 1)),
            jnp.array([[0.2]]),
            alphas=alphas,
        )
