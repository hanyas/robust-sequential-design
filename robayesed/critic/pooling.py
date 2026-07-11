"""NNX permutation-invariant deep-set Q-critic ensemble with a shared history encoder."""

from __future__ import annotations

from typing import Callable

from flax import nnx
from jax import Array
import jax.numpy as jnp

from robayesed.arch import PoolingEncoder
from robayesed.critic.head import CriticHead


class PoolingCriticEnsemble(nnx.Module):
    """Shared ``PoolingEncoder`` with an ensemble-axis ``CriticHead``."""

    def __init__(self, encoder: PoolingEncoder, heads: CriticHead, num_heads: int):
        """Store the shared encoder and the ensemble-axis head.

        Args:
            encoder: PoolingEncoder
                Per-pair MLP shared by every head in the ensemble.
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
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Encode the cached history at a single decision time.

        Args:
            observations: Array
                Observation cache, shape ``(..., T+1, obs_dim)``.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``. Bool or float.

        Returns:
            Array
                Pooled history encoding concatenated with the current
                observation and last design, shape
                ``(..., pooling_dim + obs_dim + design_dim)``.
        """
        pooled = self.encoder(observations, designs, mask.astype(designs.dtype))

        k = mask.sum(-1).astype(jnp.int32)
        k = jnp.broadcast_to(k, observations.shape[:-2])

        current_obs = jnp.take_along_axis(observations, k[..., None, None], axis=-2)[..., 0, :]

        prev = jnp.maximum(k - 1, 0)
        last_design = jnp.take_along_axis(designs, prev[..., None, None], axis=-2)[..., 0, :]
        last_design = jnp.where((k > 0)[..., None], last_design, 0.0)

        return jnp.concatenate([pooled, current_obs, last_design], axis=-1)

    def evaluate(self, hidden: Array, design: Array) -> Array:
        """Evaluate every head at the same (hidden, design).

        Args:
            hidden: Array
                Hidden state from ``encode``, shape
                ``(..., pooling_dim + obs_dim + design_dim)``.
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
                Shared hidden states from ``encode``, shape
                ``(T, N, pooling_dim + obs_dim + design_dim)``.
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
        def _evaluate(heads: CriticHead, hidden: Array, designs: Array) -> Array:
            return heads.evaluate(hidden, designs)

        return _evaluate(self.heads, hidden_b, designs)


def create_pooling_critic_ensemble(
    encoder_factory: Callable[[nnx.Rngs], PoolingEncoder],
    head_factory: Callable[[nnx.Rngs], CriticHead],
    num_heads: int = 2,
    *,
    rngs: nnx.Rngs,
) -> PoolingCriticEnsemble:
    """Build a shared-encoder set-critic ensemble.

    Args:
        encoder_factory: Callable[[nnx.Rngs], PoolingEncoder]
            Builds the shared per-pair encoder.
        head_factory: Callable[[nnx.Rngs], CriticHead]
            Builds one Q-head. Called under ``nnx.vmap`` so the resulting
            Params gain a leading ensemble axis.
        num_heads: int
            Number of critics in the ensemble.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        PoolingCriticEnsemble
            Shared-encoder ensemble with an ensemble-axis head.
    """
    encoder = encoder_factory(rngs)

    @nnx.split_rngs(splits=num_heads)
    @nnx.vmap(in_axes=0, out_axes=0, axis_size=num_heads)
    def _make_heads(rngs: nnx.Rngs) -> CriticHead:
        return head_factory(rngs)

    heads = _make_heads(rngs)
    return PoolingCriticEnsemble(encoder=encoder, heads=heads, num_heads=num_heads)
