"""Linear-model prior standard-deviation configuration."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from robayesed.envs import create_linear_bamdp
from robayesed.envs import create_linear_kalman_bamdp
from robayesed.envs import create_linear_ssm
from robayesed.envs.models.linear import GaussianPrior
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_cov_proposal


def test_linear_factories_accept_marginal_prior_stds() -> None:
    prior_stds = jnp.array([0.25, 0.5, 0.75])
    expected_cov = jnp.diag(prior_stds**2)
    kernel = create_random_walk_kernel(proposal_fn=make_cov_proposal(), num_moves=1)

    priors = (
        create_linear_ssm(prior_std=prior_stds).prior,
        create_linear_bamdp(kernel=kernel, prior_std=prior_stds).dynamics.prior,
        create_linear_kalman_bamdp(prior_std=prior_stds).dynamics.prior,
    )

    for prior in priors:
        assert isinstance(prior, GaussianPrior)
        assert jnp.allclose(prior.cov, expected_cov)


def test_scalar_linear_prior_std_remains_shared_across_parameters() -> None:
    prior = create_linear_ssm(prior_std=0.5).prior
    assert jnp.allclose(prior.cov, 0.25 * jnp.eye(3))


@pytest.mark.parametrize(
    "prior_std",
    (
        (0.5, 0.5),
        (0.5, 0.5, 0.5, 0.5),
        ((0.5,), (0.5,), (0.5,)),
        0.0,
        -0.5,
        (0.5, 0.0, 0.5),
        (0.5, -0.1, 0.5),
    ),
)
def test_linear_prior_std_rejects_bad_shape_or_nonpositive_values(prior_std: object) -> None:
    with pytest.raises(ValueError, match="prior_std"):
        create_linear_ssm(prior_std=prior_std)  # type: ignore[arg-type]
