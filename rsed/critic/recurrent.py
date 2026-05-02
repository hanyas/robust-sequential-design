"""
NNX recurrent Q-critic ensemble with a shared history encoder.
"""

from __future__ import annotations

from typing import Callable

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp

from rsed.policy.arch import MLP
from rsed.policy.arch import GruHistoryEncoder


class QHead(nnx.Module):
    """Scalar Q-head wrapping an MLP from (hidden, design) to a scalar."""

    def __init__(self, decoder: MLP):
        """Store the MLP that implements the head.

        Args:
            decoder: MLP
                Maps the concatenation of hidden state and design to a
                single scalar Q-value.
        """
        self.decoder = decoder

    def evaluate(self, hidden: Array, design: Array) -> Array:
        """Evaluate Q at a single (hidden, design) pair.

        Args:
            hidden: Array
                Hidden state, shape (..., hidden_dim).
            design: Array
                Design, shape (..., design_dim).

        Returns:
            Array
                Scalar Q-value, shape (...,).
        """
        x = jnp.concatenate([hidden, design], axis=-1)
        return jnp.squeeze(self.decoder(x), axis=-1)


class RecurrentHistoryCriticEnsemble(nnx.Module):
    """Shared ``GruHistoryEncoder`` with an ensemble-axis ``QHead``.

    The ``heads`` attribute is a single ``QHead`` instance whose Params carry
    a leading axis of size ``num_heads``, built via ``nnx.split_rngs`` +
    ``nnx.vmap``.
    """

    def __init__(self, encoder: GruHistoryEncoder, heads: QHead, num_heads: int):
        """Store the shared encoder and the ensemble-axis head.

        Args:
            encoder: GruHistoryEncoder
                Recurrent encoder shared by every head in the ensemble.
            heads: QHead
                Ensemble-axis head whose Params have a leading axis of
                size ``num_heads``.
            num_heads: int
                Number of critics in the ensemble.
        """
        self.encoder = encoder
        self.heads = heads
        self.num_heads = num_heads

    def pathwise_hidden(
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

    def evaluate_ensemble(self, hidden: Array, design: Array) -> Array:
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
        def _evaluate(heads: QHead, hidden: Array, design: Array) -> Array:
            return heads.evaluate(hidden, design)

        return _evaluate(self.heads, hidden, design)

    def evaluate_ensemble_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array:
        """Evaluate every head at each design in a leading batch axis.

        The head's MLP batches naturally over leading axes, so broadcasting
        ``hidden`` over the batch axis and applying a single ensemble-axis
        vmap is equivalent to (and cheaper than) a nested vmap.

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
        def _evaluate(heads: QHead, hidden: Array, designs: Array) -> Array:
            return heads.evaluate(hidden, designs)

        return _evaluate(self.heads, hidden, designs)


def create_recurrent_history_critic_ensemble(
    encoder_factory: Callable[[nnx.Rngs], GruHistoryEncoder],
    head_factory: Callable[[nnx.Rngs], QHead],
    num_heads: int = 2,
    *,
    rngs: nnx.Rngs,
) -> RecurrentHistoryCriticEnsemble:
    """Build a shared-encoder critic ensemble.

    ``encoder_factory`` is called once; ``head_factory`` is vmapped over
    ``num_heads`` independently-seeded replicas, producing a single ``QHead``
    instance whose Params carry a leading ensemble axis of size
    ``num_heads``.

    Args:
        encoder_factory: Callable[[nnx.Rngs], GruHistoryEncoder]
            Builds the shared recurrent encoder.
        head_factory: Callable[[nnx.Rngs], QHead]
            Builds one Q-head. Called under ``nnx.vmap`` so the resulting
            Params gain a leading ensemble axis.
        num_heads: int
            Number of critics in the ensemble.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        RecurrentHistoryCriticEnsemble
            Shared-encoder ensemble with an ensemble-axis head.
    """
    encoder = encoder_factory(rngs)

    @nnx.split_rngs(splits=num_heads)
    @nnx.vmap(in_axes=0, out_axes=0, axis_size=num_heads)
    def _make_heads(rngs: nnx.Rngs) -> QHead:
        return head_factory(rngs)

    heads = _make_heads(rngs)
    return RecurrentHistoryCriticEnsemble(encoder=encoder, heads=heads, num_heads=num_heads)
