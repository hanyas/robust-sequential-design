"""NNX recurrent Q-critic ensemble with a shared history encoder."""

from __future__ import annotations

from typing import Callable

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp

from robayesed.arch import RecurrentEncoder
from robayesed.critic.head import CriticHead


class RecurrentCriticEnsemble(nnx.Module):
    """Shared ``RecurrentEncoder`` with an ensemble-axis ``CriticHead``."""

    def __init__(self, encoder: RecurrentEncoder, heads: CriticHead, num_heads: int):
        """Store the shared encoder and the ensemble-axis head.

        Args:
            encoder: RecurrentEncoder
                Recurrent encoder shared by every head in the ensemble.
            heads: CriticHead
                Ensemble-axis head whose Params have a leading axis of
                size ``num_heads``.
            num_heads: int
                Number of critics in the ensemble.
        """
        self.encoder = encoder
        self.heads = heads
        self.num_heads = num_heads

    def encode_pathwise(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        """Run the shared encoder over a trajectory.

        Args:
            observations: Array
                Observations, shape (T, N, obs_dim).
            designs: Array
                Previous designs, shape (T, N, design_dim).

        Returns:
            Array
                Per-step hidden states, shape (T, N, hidden_dim).
        """
        return self.encoder.pathwise(observations, designs)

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
                Per-head Q-values, shape (num_heads, B, T, N).
        """
        batch_size = designs.shape[0]
        hidden = jnp.broadcast_to(hidden[None, ...], (batch_size,) + hidden.shape)

        @nnx.vmap(in_axes=(0, None, None), out_axes=0)
        def _evaluate(heads: CriticHead, hidden: Array, designs: Array) -> Array:
            return heads.evaluate(hidden, designs)

        return _evaluate(self.heads, hidden, designs)


def create_recurrent_critic_ensemble(
    encoder_factory: Callable[[nnx.Rngs], RecurrentEncoder],
    head_factory: Callable[[nnx.Rngs], CriticHead],
    num_heads: int = 2,
    *,
    rngs: nnx.Rngs,
) -> RecurrentCriticEnsemble:
    """Build a shared-encoder critic ensemble.

    Args:
        encoder_factory: Callable[[nnx.Rngs], RecurrentEncoder]
            Builds the shared recurrent encoder.
        head_factory: Callable[[nnx.Rngs], CriticHead]
            Builds one Q-head. Called under ``nnx.vmap`` so the resulting
            Params gain a leading ensemble axis.
        num_heads: int
            Number of critics in the ensemble.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        RecurrentCriticEnsemble
            Shared-encoder ensemble with an ensemble-axis head.
    """
    encoder = encoder_factory(rngs)

    @nnx.split_rngs(splits=num_heads)
    @nnx.vmap(in_axes=0, out_axes=0, axis_size=num_heads)
    def _make_heads(rngs: nnx.Rngs) -> CriticHead:
        return head_factory(rngs)

    heads = _make_heads(rngs)
    return RecurrentCriticEnsemble(encoder=encoder, heads=heads, num_heads=num_heads)
