"""Policy-head densities match the rescored log-probabilities of their samples."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from distrax import Block
from flax import nnx

from robayesed.policy import GaussDecoder
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import Tanh
from robayesed.policy.head import GaussPolicyHead


@pytest.mark.parametrize("decoder_type", [GaussDecoder, MultiHeadGaussDecoder])
def test_policy_sample_density_matches_rescoring(decoder_type):
    head = GaussPolicyHead(decoder_type(3, (4,), 2, init_log_std=-1.0, rngs=nnx.Rngs(3)), Block(Tanh(), ndims=1))
    hidden = jnp.ones((8, 3)) * 0.1
    sample, log_prob, _ = head.sample_and_log_prob(jax.random.PRNGKey(10), hidden)
    np.testing.assert_allclose(head.log_prob(sample, hidden), log_prob, rtol=1e-5, atol=1e-5)
