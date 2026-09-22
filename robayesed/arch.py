"""
Shared function-approximation blocks used by the policy, critic, and
inference packages: generic trunks, history / belief encoders, and the
SAC entropy-multiplier container.

This module must not import from other ``robayesed`` packages at runtime:
``robayesed.inference`` (via the learned-proposal blocks) and ``robayesed.envs``
both import from here, so a top-level import in either direction is
circular.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Callable
from typing import Sequence

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

if TYPE_CHECKING:
    from robayesed.types import Tokenizer


class MLP(nnx.Module):
    """Feed-forward network with configurable hidden activations."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
        activation: Callable[[Array], Array] = nnx.relu,
        rngs: nnx.Rngs,
    ):
        """Build the dense stack.

        Args:
            input_dim: int
                Input feature dimensionality.
            hidden_dim: Sequence[int]
                Widths of the hidden layers.
            output_dim: int
                Width of the output layer.
            activation: Callable
                Hidden-layer activation, defaulting to ReLU.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = input_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head = nnx.Linear(d, output_dim, rngs=rngs)
        self.activation = activation

    def __call__(self, x: Array) -> Array:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            Array
                Output of shape (..., output_dim).
        """
        # Older serialized networks have no activation attribute.
        activation = getattr(self, "activation", nnx.relu)
        for layer in self.hidden:
            x = activation(layer(x))
        return self.head(x)


class RecurrentEncoder(nnx.Module):
    """Recurrent encoder over (observation, design) pairs."""

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        hidden_dim: Sequence[int],
        cell_dim: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        """Build the dense pre-projection and the GRU cell stack.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            hidden_dim: Sequence[int]
                Widths of the pre-GRU dense stack.
            cell_dim: Sequence[int]
                Hidden widths of the stacked GRU cells.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.cell_dim = tuple(cell_dim)

        dense = []
        dense_norms = []
        d = obs_dim + design_dim
        for h in hidden_dim:
            dense.append(nnx.Linear(d, h, rngs=rngs))
            dense_norms.append(nnx.LayerNorm(h, rngs=rngs))
            d = h

        self.dense = nnx.List(dense)
        self.dense_norms = nnx.List(dense_norms)

        gru = []
        for size in cell_dim:
            gru.append(nnx.GRUCell(d, size, rngs=rngs))
            d = size
        self.gru = nnx.List(gru)
        self.output_norm = nnx.LayerNorm(cell_dim[-1], rngs=rngs)

    def __call__(
        self,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array]:
        """Advance the recurrent state by one step.

        Args:
            carry: list[Array]
                Per-cell GRU carry, one array per entry in ``cell_dim``.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array]
                (next_carry, hidden_output). The hidden output has shape
                (..., cell_dim[-1]).
        """
        y = jnp.concatenate([observation, design], axis=-1)
        for layer, norm in zip(self.dense, self.dense_norms):
            y = nnx.relu(norm(layer(y)))

        next_carry = []
        for cell, c in zip(self.gru, carry):
            new_c, y = cell(c, y)
            next_carry.append(new_c)
        return next_carry, self.output_norm(y)

    def reset(self, batch_size: int) -> list[Array]:
        """Return a zero-initialised carry for the given batch size.

        Args:
            batch_size: int
                Number of parallel sequences.

        Returns:
            list[Array]
                Zero-initialised GRU carry states.
        """
        return [jnp.zeros((batch_size, size)) for size in self.cell_dim]

    def pathwise(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        """Scan the encoder over a trajectory.

        Args:
            observations: Array
                Observations, shape (T, N, obs_dim).
            designs: Array
                Previous designs, shape (T, N, design_dim).

        Returns:
            Array
                Per-step hidden outputs, shape (T, N, cell_dim[-1]).
        """
        batch_size = observations.shape[1]
        init_carry = self.reset(batch_size)

        @jax.checkpoint
        def step(carry, args):
            obs, des = args
            next_carry, hidden = self(carry, obs, des)
            return next_carry, hidden

        _, hiddens = jax.lax.scan(step, init_carry, (observations, designs))
        return hiddens

    @property
    def dim(self) -> int:
        return self.cell_dim[-1]


class PoolingEncoder(nnx.Module):
    """Permutation-invariant deep-set reducer over a weighted token set."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        hidden_dim: Sequence[int],
        pooling_dim: int,
        *,
        activation: Callable[[Array], Array] = nnx.relu,
        rngs: nnx.Rngs,
    ):
        """Build the per-token MLP.

        Args:
            tokenizer: Tokenizer
                Produces ``(tokens, log_weights)`` and its width ``raw_dim``.
            hidden_dim: Sequence[int]
                Widths of the per-token MLP's hidden layers.
            pooling_dim: int
                Width of the per-token output and the pooled vector.
            activation: Callable
                Per-token hidden-layer activation, defaulting to ReLU.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.tokenizer = tokenizer
        self.pooling_dim = int(pooling_dim)
        self.encoder = MLP(
            input_dim=tokenizer.raw_dim,
            hidden_dim=hidden_dim,
            output_dim=pooling_dim,
            activation=activation,
            rngs=rngs,
        )

    def __call__(self, *raw: Array | None) -> Array:
        """Encode and weight-pool a batch of token sets.

        Args:
            *raw: Array | None
                The tokenizer's raw inputs (``observations, designs, mask``
                for history; ``particles, weights, nominal_weights`` for belief).
                Optional inputs follow the tokenizer's call contract.

        Returns:
            Array
                Weight-pooled encoding, shape ``(..., num_weights * pooling_dim)``
                (one weight channel for history; possibly more for belief).
        """
        tokens, log_weights = self.tokenizer(*raw)
        tokens = jnp.where(jnp.isfinite(log_weights).any(axis=-1, keepdims=True), tokens, 0.0)
        weights = jnp.exp(log_weights)  # (..., M, K)
        pooled = jnp.einsum("...mp,...mk->...kp", self.encoder(tokens), weights)
        return pooled.reshape(pooled.shape[:-2] + (-1,))

    def prefix(self, observations: Array, designs: Array) -> Array:
        """Pooled encodings of every history prefix in one pass.

        Args:
            observations: Array
                Observation cache; the shape follows the tokenizer.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.

        Returns:
            Array
                Prefix encodings, shape ``(..., T, pooling_dim)``.
        """
        ones = jnp.ones(designs.shape[:-1], designs.dtype)
        tokens, _ = self.tokenizer(observations, designs, ones)
        return jnp.cumsum(self.encoder(tokens), axis=-2)

    @property
    def dim(self) -> int:
        return self.tokenizer.num_weights * self.pooling_dim


class SetAttentionBlock(nnx.Module):
    """Pre-norm self-attention block over a set of feature vectors."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the self-attention, layer norms, and row-wise feedforward.

        Args:
            hidden_dim: int
                Feature dimension for queries, keys, values, and the output.
            num_heads: int
                Number of attention heads.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.norm1 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_dim,
            qkv_features=hidden_dim,
            out_features=hidden_dim,
            decode=False,
            rngs=rngs,
        )
        self.norm2 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        mlp_dim = 4 * hidden_dim
        self.ff1 = nnx.Linear(hidden_dim, mlp_dim, rngs=rngs)
        self.ff2 = nnx.Linear(mlp_dim, hidden_dim, rngs=rngs)

    def __call__(self, x: Array, mask: Array | None = None) -> Array:
        normed = self.norm1(x)
        x = x + self.attention(normed, mask=mask)
        x = x + self.ff2(nnx.relu(self.ff1(self.norm2(x))))
        return x


class WeightedPMA(nnx.Module):
    r"""Pooling by Multi-head Attention with importance-weight modulation."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the seed query, projection layers, and post-pool feed-forward.

        Args:
            hidden_dim: int
                Feature dimension of inputs and output. Must be divisible by
                ``num_heads``.
            num_heads: int
                Number of attention heads.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        seed_init = jax.random.normal(rngs.params(), (1, hidden_dim)) * 0.02
        self.seed = nnx.Param(seed_init)

        self.norm_x = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.norm_q = nnx.LayerNorm(hidden_dim, rngs=rngs)

        self.q_proj = nnx.Linear(hidden_dim, hidden_dim, use_bias=False, rngs=rngs)
        self.k_proj = nnx.Linear(hidden_dim, hidden_dim, use_bias=False, rngs=rngs)
        self.v_proj = nnx.Linear(hidden_dim, hidden_dim, use_bias=False, rngs=rngs)
        self.o_proj = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)

        self.norm_ff = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.ff = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)

    def __call__(self, x: Array, log_weights: Array) -> Array:
        """Aggregate the set into a single fixed-size vector.

        Args:
            x: Array
                Set features, shape ``(B, M, hidden_dim)`` or ``(M, hidden_dim)``.
            log_weights: Array
                Per-element log-weights, shape ``(B, M)`` or ``(M,)``. Added
                to attention logits before softmax.

        Returns:
            Array
                Pooled encoding, shape ``(B, hidden_dim)`` or ``(hidden_dim,)``
                depending on whether the input had a leading batch axis.
        """
        leading_shape = x.shape[:-2]
        M, D = x.shape[-2:]
        H = self.num_heads
        Dh = self.head_dim

        x_flat = x.reshape((-1, M, D))
        lw_flat = log_weights.reshape((-1, M))
        B = x_flat.shape[0]

        x_n = self.norm_x(x_flat)

        q = jnp.broadcast_to(self.seed[...], (B, 1, D))
        q_n = self.norm_q(q)

        Q = self.q_proj(q_n).reshape(B, 1, H, Dh)
        K = self.k_proj(x_n).reshape(B, M, H, Dh)
        V = self.v_proj(x_n).reshape(B, M, H, Dh)

        logits = jnp.einsum("bqhd,bkhd->bhqk", Q, K) / jnp.sqrt(Dh)
        logits = logits + lw_flat[:, None, None, :]

        attn = jax.nn.softmax(logits, axis=-1)

        pooled = jnp.einsum("bhqk,bkhd->bqhd", attn, V).reshape(B, 1, D)
        pooled = self.o_proj(pooled)

        out = q + pooled
        out = out + nnx.relu(self.ff(self.norm_ff(out)))
        out = out.squeeze(1)

        return out.reshape((*leading_shape, D))


class SetEncoder(nnx.Module):
    """Set-Transformer reducer over a weighted token set."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        hidden_dim: int,
        num_heads: int,
        num_blocks: int,
        output_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the input projection, SAB stack, PMA pool, and output projection.

        Args:
            tokenizer: Tokenizer
                Produces ``(tokens, log_weights)`` and its width ``raw_dim``.
            hidden_dim: int
                Feature dimension of the attention blocks. Must be divisible
                by ``num_heads``.
            num_heads: int
                Number of attention heads.
            num_blocks: int
                Number of stacked self-attention blocks before the pool.
            output_dim: int
                Dimensionality of the output encoding.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.tokenizer = tokenizer
        self.output_dim = int(output_dim)

        self.input_proj = nnx.Linear(tokenizer.raw_dim, hidden_dim, rngs=rngs)
        self.blocks = nnx.List(
            [SetAttentionBlock(hidden_dim=hidden_dim, num_heads=num_heads, rngs=rngs) for _ in range(num_blocks)]
        )
        self.final_norm = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.pmas = nnx.List(
            [WeightedPMA(hidden_dim=hidden_dim, num_heads=num_heads, rngs=rngs) for _ in range(tokenizer.num_weights)]
        )
        self.output_proj = nnx.Linear(tokenizer.num_weights * hidden_dim, output_dim, rngs=rngs)

    @staticmethod
    def _attention_mask_from_log_weights(log_weights: Array) -> Array:
        # log_weights: (..., M, K)
        # Returns mask broadcastable to attention logits: (..., 1, 1, M)

        valid_token = jnp.isfinite(log_weights).any(axis=-1)  # (..., M)
        any_valid_token = valid_token.any(axis=-1, keepdims=True)  # (..., 1)

        key_mask = valid_token[..., None, None, :]  # (..., 1, 1, M)

        return jnp.where(
            any_valid_token[..., None, None],
            key_mask,
            jnp.ones_like(key_mask),
        )

    @staticmethod
    def _safe_channel_log_weights(log_weights: Array) -> Array:
        # log_weights: (..., M, K)
        # If a whole channel is invalid, replace that channel with zeros,
        # giving uniform PMA weights instead of all -inf softmax logits.

        valid = jnp.isfinite(log_weights)  # (..., M, K)
        any_valid = valid.any(axis=-2, keepdims=True)  # (..., 1, K)

        return jnp.where(
            any_valid,
            log_weights,
            jnp.zeros_like(log_weights),
        )

    def __call__(self, *raw: Array | None) -> Array:
        """Encode and attention-pool a batch of token sets.

        Args:
            *raw: Array | None
                The tokenizer's raw inputs (``observations, designs, mask``
                for history; ``particles, weights, nominal_weights`` for belief).
                Optional inputs follow the tokenizer's call contract.

        Returns:
            Array
                Pooled encoding, shape ``(..., output_dim)``.
        """
        tokens, log_weights = self.tokenizer(*raw)  # log_weights (..., M, K)
        # Empty histories use the attention fallback below. Their representation
        # must not depend on future entries already present in a replay cache.
        tokens = jnp.where(jnp.isfinite(log_weights).any(axis=-1, keepdims=True), tokens, 0.0)
        x = self.input_proj(tokens)

        attn_mask = self._attention_mask_from_log_weights(log_weights)

        for block in self.blocks:
            x = block(x, mask=attn_mask)
        x = self.final_norm(x)

        safe_log_weights = self._safe_channel_log_weights(log_weights)

        # One WeightedPMA head per weight channel
        pooled = jnp.concatenate(
            tuple(
                pma(
                    jnp.where(jnp.isfinite(log_weights[..., k]).any(axis=-1)[..., None, None], x, 0.0),
                    safe_log_weights[..., k],
                )
                for k, pma in enumerate(self.pmas)
            ),
            axis=-1,
        )
        return self.output_proj(pooled)

    @property
    def dim(self) -> int:
        return self.output_dim


class MomentsEncoder(nnx.Module):
    r"""Closed-form moment reducer over a weighted token set."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        hidden_dim: Sequence[int],
        output_dim: int,
        quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.95),
        *,
        rngs: nnx.Rngs,
    ):
        """Fix the quantile grid and assemble the projection MLP.

        Args:
            tokenizer: Tokenizer
                Produces ``(tokens, log_weights)`` and its width ``raw_dim``.
            hidden_dim: Sequence[int]
                Widths of the projection MLP's hidden layers.
            output_dim: int
                Dimensionality of the output encoding.
            quantiles: Sequence[float]
                Quantile probabilities to extract per-dim from each cloud.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.tokenizer = tokenizer
        self.output_dim = int(output_dim)
        self.quantiles = nnx.data(jnp.asarray(quantiles))

        num_quantiles = self.quantiles.shape[0]
        self.proj = MLP(
            input_dim=tokenizer.num_weights * (2 + num_quantiles) * tokenizer.raw_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            rngs=rngs,
        )

    def _summarise(self, tokens: Array, weights: Array) -> Array:
        """Return per-cloud features ``[mu, sd, quantiles]`` of the tokens.

        Args:
            tokens: Array
                Standardised particles, shape ``(..., M, raw_dim)``.
            weights: Array
                Per-particle weights summing to one over the ``M`` axis,
                shape ``(..., M)``.

        Returns:
            Array
                Features of shape ``(..., (2 + num_quantiles) * raw_dim)``.
        """
        from robayesed.inference.statistics import weighted_quantiles

        total = jnp.sum(weights, axis=-1, keepdims=True)
        weights = weights / jnp.where(total > 0.0, total, 1.0)
        tokens = jnp.where(weights[..., None] > 0.0, tokens, 0.0)
        mu = jnp.einsum("...m,...md->...d", weights, tokens)
        var = jnp.einsum("...m,...md->...d", weights, (tokens - mu[..., None, :]) ** 2)
        # A point mass has zero spread and zero spread gradient. Avoid the
        # undefined sqrt derivative at zero, including for empty histories.
        sd = jnp.where(var > 0.0, jnp.sqrt(jnp.where(var > 0.0, var, 1.0)), 0.0)

        quants = weighted_quantiles(tokens, weights, self.quantiles)
        quants_flat = quants.reshape(quants.shape[:-2] + (-1,))
        return jnp.concatenate([mu, sd, quants_flat], axis=-1)

    def __call__(self, *raw: Array | None) -> Array:
        """Encode a batch of token sets via weighted summary statistics.

        Args:
            *raw: Array | None
                The tokenizer's raw inputs (``particles, weights, nominal_weights``
                for belief). Optional inputs follow the tokenizer's call contract.

        Returns:
            Array
                Encodings, shape ``(..., output_dim)``.
        """
        tokens, log_weights = self.tokenizer(*raw)  # log_weights (..., M, K)
        weights = jnp.exp(log_weights)
        feats = jnp.concatenate(
            [self._summarise(tokens, weights[..., k]) for k in range(self.tokenizer.num_weights)],
            axis=-1,
        )
        return self.proj(feats)

    @property
    def dim(self) -> int:
        return self.output_dim
