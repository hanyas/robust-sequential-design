"""
NNX permutation-invariant deep-set Q-critic ensemble with a shared history encoder.
"""

from __future__ import annotations

from typing import Callable

from flax import nnx
from jax import Array
import jax.numpy as jnp

from rsed.critic.recurrent import QHead
from rsed.policy.arch import PooledHistoryEncoder


class PooledHistoryCriticEnsemble(nnx.Module):
    """Shared ``PooledHistoryEncoder`` with an ensemble-axis ``QHead``.

    Mirrors ``RecurrentHistoryCriticEnsemble`` but with a permutation-invariant
    deep-set encoder over completed history pairs. The hidden at decision
    step ``t`` is the masked sum-pool of pairs ``0..t-1``; pathwise this is
    a causal cumulative sum.
    """

    def __init__(self, encoder: PooledHistoryEncoder, heads: QHead, num_heads: int):
        """Store the shared encoder and the ensemble-axis head.

        Args:
            encoder: PooledHistoryEncoder
                Per-pair MLP shared by every head in the ensemble.
            heads: QHead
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
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Pooled history encoding at a single decision time.

        Mirrors ``PooledHistoryGaussPolicy.encode``: ``mask`` selects which
        ``(design[k], observation[k+1])`` pairs are valid (1.0) vs padding
        (0.0).

        Args:
            observations: Array
                Observation cache, shape ``(..., T+1, obs_dim)``.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``. Bool or float.

        Returns:
            Array
                Pooled history encoding, shape ``(..., pooling_dim)``.
        """
        pair_obs = observations[..., 1:, :]
        return self.encoder(pair_obs, designs, mask.astype(designs.dtype))

    def evaluate_ensemble(self, hidden: Array, design: Array) -> Array:
        """Evaluate every head at the same (hidden, design).

        Args:
            hidden: Array
                Hidden state, shape (..., pooling_dim).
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

        Args:
            hidden: Array
                Shared hidden states, shape (T, N, pooling_dim).
            designs: Array
                Designs with a leading batch axis B, shape
                (M, T, N, design_dim).

        Returns:
            Array
                Per-head Q-values, shape (num_heads, M, T, N).
        """
        batch_size = designs.shape[0]
        hidden_b = jnp.broadcast_to(hidden[None, ...], (batch_size,) + hidden.shape)

        @nnx.vmap(in_axes=(0, None, None), out_axes=0)
        def _evaluate(heads: QHead, hidden: Array, designs: Array) -> Array:
            return heads.evaluate(hidden, designs)

        return _evaluate(self.heads, hidden_b, designs)


def create_pooled_history_critic_ensemble(
    encoder_factory: Callable[[nnx.Rngs], PooledHistoryEncoder],
    head_factory: Callable[[nnx.Rngs], QHead],
    num_heads: int = 2,
    *,
    rngs: nnx.Rngs,
) -> PooledHistoryCriticEnsemble:
    """Build a shared-encoder set-critic ensemble.

    ``encoder_factory`` is called once; ``head_factory`` is vmapped over
    ``num_heads`` independently-seeded replicas.

    Args:
        encoder_factory: Callable[[nnx.Rngs], PooledHistoryEncoder]
            Builds the shared per-pair encoder.
        head_factory: Callable[[nnx.Rngs], QHead]
            Builds one Q-head. Called under ``nnx.vmap`` so the resulting
            Params gain a leading ensemble axis.
        num_heads: int
            Number of critics in the ensemble.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        PooledHistoryCriticEnsemble
            Shared-encoder ensemble with an ensemble-axis head.
    """
    encoder = encoder_factory(rngs)

    @nnx.split_rngs(splits=num_heads)
    @nnx.vmap(in_axes=0, out_axes=0, axis_size=num_heads)
    def _make_heads(rngs: nnx.Rngs) -> QHead:
        return head_factory(rngs)

    heads = _make_heads(rngs)
    return PooledHistoryCriticEnsemble(encoder=encoder, heads=heads, num_heads=num_heads)
