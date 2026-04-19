from __future__ import annotations

from functools import partial
from typing import List

import jax
from distrax import Bijector, MultivariateNormalDiag, Transformed
from flax.training.train_state import TrainState
from jax import Array
from jax import numpy as jnp
from jax import random

from rsed.policies.arch import MLP, GaussDecoder, HistoryEncoder
from rsed.types import Carry, Parameters, Policy, PRNGKey


def create_gauss_recurrent_policy(
    encoder: HistoryEncoder,
    decoder: GaussDecoder,
    bijector: Bijector,
) -> Policy:
    """Build a recurrent Gaussian policy from an encoder, decoder, and bijector.

    Args:
        encoder: HistoryEncoder
            RNN encoder that maps observations and designs to a hidden state.
        decoder: GaussDecoder
            Gaussian head that maps hidden state to mean and log-std.
        bijector: Bijector
            Invertible transform applied to the Gaussian samples.

    Returns:
        Policy
            Assembled recurrent policy.
    """

    def reset(batch_size: int) -> List[Carry]:
        return encoder.reset(batch_size)

    def init(
        rng_key: PRNGKey,
        obs_dim: int,
        design_dim: int,
        batch_size: int,
    ) -> Parameters:
        dummy_carry = encoder.reset(batch_size)
        dummy_key, encoder_key, decoder_key = random.split(rng_key, 3)
        dummy_obs = random.normal(dummy_key, (batch_size, obs_dim))
        dummy_design = random.normal(dummy_key, (batch_size, design_dim))

        encoder_params = encoder.init(encoder_key, dummy_carry, dummy_obs, dummy_design)["params"]
        _, dummy_hidden = encoder.apply({"params": encoder_params}, dummy_carry, dummy_obs, dummy_design)
        decoder_params = decoder.init(decoder_key, dummy_hidden)["params"]
        return {"encoder": encoder_params, "decoder": decoder_params}

    def sample(
        rng_key: PRNGKey,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[List[Carry], Array, Array]:
        next_carry, hidden = encoder.apply({"params": params["encoder"]}, carry, observation, design)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        next_design = trans_dist.sample(seed=rng_key)
        return next_carry, next_design, bijector.forward(mean)

    def log_prob(
        next_design: Array,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> Array:
        _, hidden = encoder.apply({"params": params["encoder"]}, carry, observation, design)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        return trans_dist.log_prob(next_design)

    def sample_and_log_prob(
        rng_key: PRNGKey,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[List[Carry], Array, Array, Array]:
        next_carry, hidden = encoder.apply({"params": params["encoder"]}, carry, observation, design)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        next_design, log_prob = trans_dist.sample_and_log_prob(seed=rng_key)
        return next_carry, next_design, log_prob, bijector.forward(mean)

    def carry_and_log_prob(
        next_design: Array,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[List[Carry], Array]:
        next_carry, hidden = encoder.apply({"params": params["encoder"]}, carry, observation, design)
        mean, log_std = decoder.apply({"params": params["decoder"]}, hidden)
        base_dist = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        trans_dist = Transformed(distribution=base_dist, bijector=bijector)
        log_prob = trans_dist.log_prob(next_design)
        return next_carry, log_prob

    def pathwise_log_prob(
        params: Parameters,
        observations: Array,
        designs: Array,
    ) -> Array:

        def log_prob_fn(carry, args):
            next_design, observation, prev_design = args
            next_carry, log_prob_inc = carry_and_log_prob(
                next_design=next_design,
                params=params,
                carry=carry,
                observation=observation,
                design=prev_design,
            )
            return next_carry, log_prob_inc

        _, batch_size, _ = designs.shape
        init_carry = encoder.reset(batch_size)

        _, log_probs = jax.lax.scan(
            f=log_prob_fn,
            init=init_carry,
            xs=(designs[1:, ...], observations[:-1], designs[:-1]),
        )
        return jnp.sum(log_probs, axis=0)

    def mean(
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[List[Carry], Array]:
        next_carry, hidden = encoder.apply({"params": params["encoder"]}, carry, observation, design)
        m, _ = decoder.apply({"params": params["decoder"]}, hidden)
        return next_carry, bijector.forward(m)

    def entropy(params: Parameters) -> Array:
        return decoder.entropy(params["decoder"]["log_std"])

    return Policy(
        kind="recurrent",
        dim=decoder.dim,
        init=init,
        reset=reset,
        sample=sample,
        mean=mean,
        entropy=entropy,
        log_prob=log_prob,
        pathwise_log_prob=pathwise_log_prob,
        carry_and_log_prob=carry_and_log_prob,
        sample_and_log_prob=sample_and_log_prob,
    )


@partial(jax.jit, static_argnames=("policy",))
def train_gauss_recurrent_policy(
    learner: TrainState,
    policy: Policy,
    observations: Array,
    designs: Array,
) -> tuple[TrainState, Array]:
    """Update policy parameters by maximising the pathwise log-probability.

    Args:
        learner: TrainState
            Current Optax train state holding parameters and optimizer state.
        policy: Policy
            Recurrent policy with a pathwise_log_prob method.
        observations: Array
            Trajectory observations used for the M-step.
        designs: Array
            Trajectory designs used for the M-step.

    Returns:
        tuple[TrainState, Array]
            Updated train state and scalar loss.
    """

    def loss_fn(params):
        log_probs = policy.pathwise_log_prob(params, observations, designs)
        return -1.0 * jnp.mean(log_probs)

    loss, grads = jax.value_and_grad(loss_fn)(learner.params)
    learner = learner.apply_gradients(grads=grads)
    return learner, loss


def create_uniform_recurrent_policy(
    low: Array,
    high: Array,
) -> Policy:
    """Build a recurrent policy that samples uniformly in [low, high].

    Args:
        low: Array
            Lower bound of the uniform distribution.
        high: Array
            Upper bound of the uniform distribution.

    Returns:
        Policy
            Uniform recurrent policy.
    """
    dim = int(jnp.asarray(low).shape[-1])

    def init(
        rng_key: PRNGKey,
        obs_dim: int,
        design_dim_: int,
        batch_size: int,
    ) -> Parameters:
        return {}

    def reset(batch_size: int):
        return None

    def sample(
        rng_key: PRNGKey,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[None, Array, Array]:
        batch_size = observation.shape[0]
        next_design = random.uniform(key=rng_key, shape=(batch_size, dim), minval=low, maxval=high)
        return None, next_design, next_design

    def log_prob(
        next_design: Array,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> Array:
        raise NotImplementedError

    def carry_and_log_prob(
        next_design: Array,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[None, Array]:
        raise NotImplementedError

    def sample_and_log_prob(
        rng_key: PRNGKey,
        params: Parameters,
        carry: List[Carry],
        observation: Array,
        design: Array,
    ) -> tuple[None, Array, Array, Array]:
        raise NotImplementedError

    def pathwise_log_prob(params: Parameters, observations: Array, designs: Array) -> Array:
        raise NotImplementedError

    def mean(
        params: Parameters,
        carry,
        observation: Array,
        design: Array,
    ) -> tuple[None, Array]:
        raise NotImplementedError

    def entropy(params: Parameters) -> Array:
        raise NotImplementedError

    return Policy(
        kind="recurrent",
        dim=dim,
        init=init,
        reset=reset,
        sample=sample,
        mean=mean,
        entropy=entropy,
        log_prob=log_prob,
        pathwise_log_prob=pathwise_log_prob,
        carry_and_log_prob=carry_and_log_prob,
        sample_and_log_prob=sample_and_log_prob,
    )
