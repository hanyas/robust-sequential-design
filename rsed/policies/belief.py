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

from rsed.types import (
    PRNGKey,
    Parameters,
    Policy,
)
from rsed.policies.arch import (
    BeliefEncoder,
    GaussDecoder,
    MLP,
)


def create_gauss_belief_policy(
    encoder: BeliefEncoder,
    decoder: GaussDecoder,
    bijector: Bijector,
) -> Policy:
    """Build a belief-conditioned Gaussian policy from an encoder, decoder, and bijector.

    Args:
        encoder: BeliefEncoder
            Set-transformer encoder that maps a particle cloud to a hidden state.
        decoder: GaussDecoder
            Gaussian head that maps hidden state to mean and log-std.
        bijector: Bijector
            Invertible transform applied to the Gaussian samples.

    Returns:
        Policy
            Assembled belief-conditioned policy.
    """

    def reset(batch_size: int):
        return None

    def init(
        rng_key: PRNGKey,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Parameters:
        encoder_key, decoder_key = random.split(rng_key)
        encoder_params = encoder.init(encoder_key, particles, alpha_weights, nominal_weights)["params"]
        dummy_hidden = encoder.apply({"params": encoder_params}, particles, alpha_weights, nominal_weights)
        decoder_params = decoder.init(decoder_key, dummy_hidden)["params"]
        return {"encoder": encoder_params, "decoder": decoder_params}

    def sample(
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[None, Array, Array]:
        hidden = encoder.apply({"params": params["encoder"]}, particles, alpha_weights, nominal_weights)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        designs = trans_dist.sample(seed=rng_key)
        return None, designs, bijector.forward(mean)

    def log_prob(
        designs: Array,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        hidden = encoder.apply({"params": params["encoder"]}, particles, alpha_weights, nominal_weights)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        return trans_dist.log_prob(designs)

    def sample_and_log_prob(
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[None, Array, Array, Array]:
        hidden = encoder.apply({"params": params["encoder"]}, particles, alpha_weights, nominal_weights)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        designs, log_prob = trans_dist.sample_and_log_prob(seed=rng_key)
        return None, designs, log_prob, bijector.forward(mean)

    def mean(
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        hidden = encoder.apply({"params": params["encoder"]}, particles, alpha_weights, nominal_weights)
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
    particles: Array,
    alpha_weights: Array,
    nominal_weights: Array,
) -> tuple[TrainState, Array]:
    """Update policy parameters by maximising the log-probability of sampled designs.

    Args:
        learner: TrainState
            Current Optax train state holding parameters and optimizer state.
        policy: Policy
            Belief-conditioned policy with a log_prob method.
        designs: Array
            Designs sampled from the policy used for the M-step.
        particles: Array
            SMC particles representing the current belief.
        alpha_weights: Array
            Alpha-tilted importance weights.
        nominal_weights: Array
            Nominal importance weights.

    Returns:
        tuple[TrainState, Array]
            Updated train state and scalar loss.
    """

    def loss_fn(params):
        log_probs = policy.log_prob(designs, params, particles, alpha_weights, nominal_weights)
        return -1.0 * jnp.mean(log_probs)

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
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Parameters:
        return {}

    def reset(batch_size: int):
        return None

    def sample(
        rng_key: PRNGKey,
        params: Parameters,
        _particles: Array,
        _alpha_weights: Array,
        _nominal_weights: Array,
        sample_shape: tuple[int, ...] = (),
    ) -> tuple[None, Array, Array]:
        design = random.uniform(key=rng_key, shape=(*sample_shape, dim), minval=low, maxval=high)
        return None, design, design

    def log_prob(
        next_design: Array,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        raise NotImplementedError

    def sample_and_log_prob(
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[None, Array, Array, Array]:
        raise NotImplementedError

    def mean(
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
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
