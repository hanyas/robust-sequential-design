from __future__ import annotations

from functools import partial
from typing import Sequence

import jax
from jax import Array, random, numpy as jnp

import flax.linen as nn
from flax.training.train_state import TrainState
from distrax import (
    Bijector,
    Transformed,
    MultivariateNormalDiag,
)

from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.types import (
    PRNGKey,
    Parameters,
    Policy,
    SMCBelief,
)
from rsed.policies.arch import (
    BeliefEncoder,
    GaussDecoder,
)


def create_gauss_belief_policy(
    encoder: BeliefEncoder,
    decoder: GaussDecoder,
    bijector: Bijector,
    alpha: float,
) -> Policy:
    """Build a belief-conditioned Gaussian policy from an encoder, decoder, and bijector.

    Args:
        encoder: BeliefEncoder
            Set-transformer encoder that maps a particle cloud to a hidden state.
        decoder: GaussDecoder
            Gaussian head that maps the concatenated belief/state representation
            to mean and log-std.
        bijector: Bijector
            Invertible transform applied to the Gaussian samples.
        alpha: float
            Robustness parameter in (0, 1].

    Returns:
        Policy
            Assembled belief-conditioned policy.
    """

    def reset(batch_size: int):
        return None

    def init(
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> Parameters:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
        encoder_key, decoder_key = random.split(rng_key)
        encoder_params = encoder.init(encoder_key, belief.particles, belief.weights, nominal_weights)["params"]
        dummy_hidden = encoder.apply({"params": encoder_params}, belief.particles, belief.weights, nominal_weights)
        dummy_hidden = jnp.concatenate([dummy_hidden, observation], axis=-1)
        decoder_params = decoder.init(decoder_key, dummy_hidden)["params"]
        return {"encoder": encoder_params, "decoder": decoder_params}

    def sample(
        rng_key: PRNGKey,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[None, Array, Array]:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
        hidden = encoder.apply({"params": params["encoder"]}, belief.particles, belief.weights, nominal_weights)
        hidden = jnp.concatenate([hidden, observation], axis=-1)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        designs = trans_dist.sample(seed=rng_key)
        return None, designs, bijector.forward(mean)

    def log_prob(
        designs: Array,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
        hidden = encoder.apply({"params": params["encoder"]}, belief.particles, belief.weights, nominal_weights)
        hidden = jnp.concatenate([hidden, observation], axis=-1)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        return trans_dist.log_prob(designs)

    def sample_and_log_prob(
        rng_key: PRNGKey,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[None, Array, Array, Array]:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
        hidden = encoder.apply({"params": params["encoder"]}, belief.particles, belief.weights, nominal_weights)
        hidden = jnp.concatenate([hidden, observation], axis=-1)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        designs, log_prob = trans_dist.sample_and_log_prob(seed=rng_key)
        return None, designs, log_prob, bijector.forward(mean)

    def mean(
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
        hidden = encoder.apply({"params": params["encoder"]}, belief.particles, belief.weights, nominal_weights)
        hidden = jnp.concatenate([hidden, observation], axis=-1)
        mean, _ = decoder.apply({"params": params["decoder"]}, hidden)
        return bijector.forward(mean)

    def entropy(params: Parameters) -> Array:
        return decoder.entropy(params["decoder"]["log_std"])

    return Policy(
        kind="belief",
        dim=decoder.dim,
        init=init,
        reset=reset,
        sample=sample,
        mean=mean,
        entropy=entropy,
        log_prob=log_prob,
        sample_and_log_prob=sample_and_log_prob,
    )


@partial(jax.jit, static_argnames="policy")
def train_gauss_belief_policy(
    learner: TrainState,
    policy: Policy,
    designs: Array,
    beliefs: SMCBelief,
    observations: Array,
) -> tuple[TrainState, Array]:
    """Update policy parameters by maximising the log-probability of sampled designs.

    Args:
        learner: TrainState
            Current Optax train state holding parameters and optimizer state.
        policy: Policy
            Belief-conditioned policy with a log_prob method.
        designs: Array
            Designs sampled from the policy used for the M-step.
        beliefs: SMCBelief
            Per-particle belief states (the policy internally derives nominal weights).
        observations: Array
            Current observations aligned with the decision times of ``designs``.

    Returns:
        tuple[TrainState, Array]
            Updated train state and scalar loss.
    """

    def loss_fn(params):
        log_probs = jax.vmap(
            lambda d, b, o: policy.log_prob(d, params, b, o),
            in_axes=(0, 0, 0),
        )(designs, beliefs, observations)
        return -1.0 * jnp.mean(jnp.sum(log_probs, axis=0))

    loss, grads = jax.value_and_grad(loss_fn)(learner.params)
    learner = learner.apply_gradients(grads=grads)
    return learner, loss


def create_uniform_belief_policy(
    low: Array,
    high: Array,
) -> Policy:
    """Build a belief-conditioned policy that samples uniformly in [low, high].

    Args:
        low: Array
            Lower bound of the uniform distribution.
        high: Array
            Upper bound of the uniform distribution.

    Returns:
        Policy
            Uniform belief-conditioned policy.
    """
    dim = int(jnp.asarray(low).shape[-1])

    def init(
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> Parameters:
        return {}

    def reset(batch_size: int):
        return None

    def sample(
        rng_key: PRNGKey,
        params: Parameters,
        _belief: SMCBelief,
        observation: Array,
        sample_shape: tuple[int, ...] = (),
    ) -> tuple[None, Array, Array]:
        design = random.uniform(key=rng_key, shape=(*sample_shape, dim), minval=low, maxval=high)
        return None, design, design

    def log_prob(
        next_design: Array,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        raise NotImplementedError

    def sample_and_log_prob(
        rng_key: PRNGKey,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[None, Array, Array, Array]:
        raise NotImplementedError

    def mean(
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        raise NotImplementedError

    def entropy(params: Parameters) -> Array:
        raise NotImplementedError

    return Policy(
        kind="belief",
        dim=dim,
        init=init,
        reset=reset,
        sample=sample,
        mean=mean,
        entropy=entropy,
        log_prob=log_prob,
        sample_and_log_prob=sample_and_log_prob,
    )
