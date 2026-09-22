"""NNX belief- and observation-conditioned Q-critic ensemble."""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
from flax import nnx
from jax import Array

from robayesed.arch import SetEncoder
from robayesed.critic.head import CriticHead
from robayesed.types import SMCBelief


class SetCriticEnsemble(nnx.Module):
    """Shared ``SetEncoder`` with an ensemble-axis ``CriticHead``."""

    def __init__(
        self,
        encoder: SetEncoder,
        heads: CriticHead,
        num_heads: int,
    ):
        """Store the shared encoder and the ensemble-axis head.

        Args:
            encoder: SetEncoder
                Set-transformer encoder over the particle cloud, shared by
                every head.
            heads: CriticHead
                Ensemble-axis head whose Params have a leading axis of
                size ``num_heads``.
            num_heads: int
                Number of critics in the ensemble.
        """
        self.encoder = encoder
        self.heads = heads
        self.num_heads = num_heads

    def encode(
        self,
        belief: SMCBelief,
        observation: Array,
        *,
        nominal_weights: Array | None = None,
    ) -> Array:
        """Encode the belief and current observation into a decoder input.

        Args:
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation, shape (..., obs_dim).
            nominal_weights: Array | None
                Normalised nominal posterior weights, shape (..., M).
                Required when the tokenizer uses the nominal weight channel;
                otherwise ignored.

        Returns:
            Array
                Belief encoding concatenated with the observation, shape
                (..., encoder.out_dim + obs_dim).
        """
        belief_hidden = self.encoder(belief.particles, belief.weights, nominal_weights)
        return jnp.concatenate([belief_hidden, observation], axis=-1)

    def evaluate(self, hidden: Array, design: Array) -> Array:
        """Evaluate every head at the same (hidden, design).

        Args:
            hidden: Array
                Hidden state, shape (..., hidden_dim).
            design: Array
                Design, shape (..., design_dim).

        Returns:
            Array
                Per-head Q-values, shape (num_heads, ...).
        """

        @nnx.vmap(in_axes=(0, None, None), out_axes=0)
        def _evaluate(heads: CriticHead, hidden: Array, design: Array) -> Array:
            return heads.evaluate(hidden, design)

        return _evaluate(self.heads, hidden, design)

    def evaluate_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array:
        """Evaluate every head at each design in a leading batch axis.

        Args:
            hidden: Array
                Shared hidden states, shape (T, N, hidden_dim).
            designs: Array
                Designs with a leading batch axis B, shape
                (M, T, N, design_dim).

        Returns:
            Array
                Per-head Q-values, shape (num_heads, M, T, N).
        """
        batch_size = designs.shape[0]
        hidden = jnp.broadcast_to(hidden[None, ...], (batch_size,) + hidden.shape)

        @nnx.vmap(in_axes=(0, None, None), out_axes=0)
        def _evaluate(heads: CriticHead, hidden: Array, designs: Array) -> Array:
            return heads.evaluate(hidden, designs)

        return _evaluate(self.heads, hidden, designs)


def create_set_critic_ensemble(
    encoder_factory: Callable[[nnx.Rngs], SetEncoder],
    head_factory: Callable[[nnx.Rngs], CriticHead],
    num_heads: int,
    *,
    rngs: nnx.Rngs,
) -> SetCriticEnsemble:
    """Build a shared-encoder belief-critic ensemble.

    Args:
        encoder_factory: Callable[[nnx.Rngs], SetEncoder]
            Builds the shared belief encoder.
        head_factory: Callable[[nnx.Rngs], CriticHead]
            Builds one Q-head. Called under ``nnx.vmap`` so the resulting
            Params gain a leading ensemble axis.
        num_heads: int
            Number of critics in the ensemble.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        SetCriticEnsemble
            Shared-encoder ensemble with an ensemble-axis head.
    """
    encoder = encoder_factory(rngs)

    @nnx.split_rngs(splits=num_heads)
    @nnx.vmap(in_axes=0, out_axes=0, axis_size=num_heads)
    def _make_heads(rngs: nnx.Rngs) -> CriticHead:
        return head_factory(rngs)

    heads = _make_heads(rngs)
    return SetCriticEnsemble(
        encoder=encoder,
        heads=heads,
        num_heads=num_heads,
    )
