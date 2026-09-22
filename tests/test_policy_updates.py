"""Single supervised policy updates cover the retained policy-gradient paths."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from distrax import Block
from flax import nnx

from robayesed.arch import PoolingEncoder
from robayesed.arch import RecurrentEncoder
from robayesed.arch import SetEncoder
from robayesed.policy import GaussDecoder
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import GaussRecurrentPolicy
from robayesed.policy import GaussSetPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import Tanh
from robayesed.policy import train_gauss_pooling_policy
from robayesed.policy import train_gauss_recurrent_policy
from robayesed.policy import train_gauss_set_policy
from robayesed.policy.head import GaussPolicyHead
from robayesed.tokenizer import BeliefTokenizer
from robayesed.tokenizer import PairTokenizer
from robayesed.types import SMCBelief


@pytest.mark.parametrize("decoder_type", [GaussDecoder, MultiHeadGaussDecoder])
def test_policy_sample_density_matches_rescoring(decoder_type):
    head = GaussPolicyHead(decoder_type(3, (4,), 2, init_log_std=-1.0, rngs=nnx.Rngs(3)), Block(Tanh(), ndims=1))
    hidden = jnp.ones((8, 3)) * 0.1
    sample, log_prob, _ = head.sample_and_log_prob(jax.random.PRNGKey(10), hidden)
    np.testing.assert_allclose(head.log_prob(sample, hidden), log_prob, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["pooling", "recurrent", "belief", "belief_nominal"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_one_policy_gradient_m_step_respects_its_sign(kind, sign):
    observations = jnp.array([[[0.4], [0.2], [-0.1]], [[0.1], [0.3], [0.2]]])
    designs = jnp.array([[[0.1], [-0.2]], [[-0.3], [0.2]]])
    if kind == "pooling":
        encoder = PoolingEncoder(PairTokenizer(1, 1), (4,), 3, rngs=nnx.Rngs(1))
        policy = GaussPoolingPolicy(encoder, GaussDecoder(5, (4,), 1, rngs=nnx.Rngs(2)), Block(Tanh(), ndims=1))
        masks = jnp.array([[1.0, 0.0], [1.0, 0.0]])
        update = partial(
            train_gauss_pooling_policy,
            policy=policy,
            observations=observations,
            designs=designs,
            masks=masks,
            targets=designs[:, 1],
            sign=sign,
        )
        objective = lambda: policy.log_prob(designs[:, 1], observations, designs, masks).mean()
    elif kind == "recurrent":
        encoder = RecurrentEncoder(1, 1, (4,), (3,), rngs=nnx.Rngs(1))
        policy = GaussRecurrentPolicy(encoder, GaussDecoder(3, (4,), 1, rngs=nnx.Rngs(2)), Block(Tanh(), ndims=1))
        time_obs = observations.swapaxes(0, 1)
        time_designs = jnp.concatenate([jnp.zeros((1, 2, 1)), designs.swapaxes(0, 1)])
        update = partial(
            train_gauss_recurrent_policy, policy=policy, observations=time_obs, designs=time_designs, sign=sign
        )
        objective = lambda: policy.pathwise_log_prob(time_obs, time_designs).mean()
    else:
        use_nominal = kind == "belief_nominal"
        encoder = SetEncoder(
            BeliefTokenizer(1, jnp.zeros(1), jnp.ones(1), use_nominal=use_nominal), 4, 1, 1, 3, rngs=nnx.Rngs(1)
        )
        policy = GaussSetPolicy(encoder, GaussDecoder(4, (4,), 1, rngs=nnx.Rngs(2)), Block(Tanh(), ndims=1))
        weights = jnp.full((2, 3), 1 / 3)
        belief = SMCBelief(
            jnp.array([[[0.1], [0.3], [-0.2]], [[0.4], [-0.3], [0.2]]]),
            jnp.log(weights),
            weights,
            jnp.broadcast_to(jnp.arange(3), (2, 3)),
            jnp.zeros((2, 3)),
            jnp.zeros((2, 3)),
        )
        nominal_weights = jnp.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]]) if use_nominal else None
        update = partial(
            train_gauss_set_policy,
            policy=policy,
            designs=designs[:, 1],
            beliefs=belief,
            observations=observations[:, 1],
            nominal_weights=nominal_weights,
            sign=sign,
        )
        objective = lambda: policy.log_prob(
            designs[:, 1], belief, observations[:, 1], nominal_weights=nominal_weights
        ).mean()
    optimizer = nnx.Optimizer(policy, optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(1e-4)), wrt=nnx.Param)
    before = objective()
    _, norm = update(optimizer=optimizer)
    assert jnp.isfinite(norm) and norm > 0.0
    assert sign * (objective() - before) > 0.0
