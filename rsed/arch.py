"""
Shared function-approximation blocks used by the policy, critic, and
inference packages: generic trunks, history / belief encoders, and the
SAC entropy-multiplier container.

This module must not import from other ``rsed`` packages at runtime:
``rsed.inference`` (via the learned-proposal blocks) and ``rsed.envs``
both import from here, so a top-level import in either direction is
circular.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp

if TYPE_CHECKING:
    from rsed.envs.types import Normalizer
    from rsed.types import Tokenizer


class MLP(nnx.Module):
    """Feed-forward network with ReLU activations."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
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

    def __call__(self, x: Array) -> Array:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            Array
                Output of shape (..., output_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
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


class PairTokenizer(nnx.Module):
    """Unit = one ``(design, observation)`` history pair.

    Consumes ``T`` observations already aligned to their designs (the caller
    drops the initial observation), so token ``s`` is
    ``(designs[..., s, :], observations[..., s, :])`` with log-weight
    ``log(mask[..., s])``.
    """

    def __init__(self, obs_dim: int, design_dim: int, *, normalizer: Normalizer | None = None):
        """Store the dimensions and an optional observation normaliser.

        Args:
            obs_dim: int
                Observation dimensionality at each step.
            design_dim: int
                Design dimensionality at each step.
            normalizer: Normalizer | None
                Constant per-dim affine layer applied to observations before
                concatenation. ``None`` disables observation rescaling.
                Designs are passed through unchanged (they already lie in
                ``[-1, 1]^design_dim`` from the policy's Tanh squash).
        """
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)
        self.normalizer = normalizer

    @property
    def raw_dim(self) -> int:
        return self.obs_dim + self.design_dim

    def __call__(self, observations: Array, designs: Array, mask: Array) -> tuple[Array, Array]:
        """Featurise each pair and read off its log-weight.

        Args:
            observations: Array
                Per-pair observations, shape ``(..., T, obs_dim)``.
            designs: Array
                Chosen designs, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``.

        Returns:
            tuple[Array, Array]
                Tokens ``(..., T, raw_dim)`` and log-weights ``(..., T)``.
        """
        if self.normalizer is not None:
            observations = self.normalizer(observations)
        tokens = jnp.concatenate([designs, observations], axis=-1)
        return tokens, jnp.log(mask)


class TransitionTokenizer(nnx.Module):
    """Unit = one ``(design, observation, next observation)`` transition triple.

    Token ``s`` is ``(designs[..., s, :], observations[..., s, :],
    observations[..., s + 1, :])`` — the sufficient inputs of one likelihood
    factor ``f(x_{s+1} | x_s, xi_s, theta)`` — so it consumes the full
    ``T + 1`` observation cache, slices both endpoints internally, and reads
    its log-weight off ``mask``.
    """

    def __init__(self, obs_dim: int, design_dim: int, *, normalizer: Normalizer | None = None):
        """Store the dimensions and an optional observation normaliser.

        Args:
            obs_dim: int
                Observation dimensionality at each step.
            design_dim: int
                Design dimensionality at each step.
            normalizer: Normalizer | None
                Constant per-dim affine layer applied to observations before
                concatenation. ``None`` disables observation rescaling.
        """
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)
        self.normalizer = normalizer

    @property
    def raw_dim(self) -> int:
        return self.design_dim + 2 * self.obs_dim

    def __call__(self, observations: Array, designs: Array, mask: Array) -> tuple[Array, Array]:
        """Featurise each transition and read off its log-weight.

        Args:
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-triple validity mask, shape ``(..., T)``.

        Returns:
            tuple[Array, Array]
                Tokens ``(..., T, raw_dim)`` and log-weights ``(..., T)``.
        """
        if self.normalizer is not None:
            observations = self.normalizer(observations)
        tokens = jnp.concatenate(
            [designs, observations[..., :-1, :], observations[..., 1:, :]],
            axis=-1,
        )
        return tokens, jnp.log(mask)


class BeliefTokenizer(nnx.Module):
    """Unit = one standardised particle of a weighted belief cloud.

    Token ``i`` is the prior-standardised particle
    ``(theta_i - prior_mean) / prior_std`` with log-weight
    ``log(weights_i)`` — the importance weight of that particle. Feeds the
    same reducers as the history tokenizers.
    """

    def __init__(self, particle_dim: int, prior_mean: Array, prior_std: Array):
        """Store the particle dimension and the standardising prior moments.

        Args:
            particle_dim: int
                Dimensionality of each particle (theta-dim).
            prior_mean: Array
                Per-dim location used to centre particles, shape
                ``(particle_dim,)``.
            prior_std: Array
                Per-dim scale used to standardise particles, shape
                ``(particle_dim,)``.
        """
        self.particle_dim = int(particle_dim)
        self.prior_mean = nnx.data(jnp.asarray(prior_mean))
        self.prior_std = nnx.data(jnp.asarray(prior_std))

    @property
    def raw_dim(self) -> int:
        return self.particle_dim

    def __call__(
        self,
        particles: Array,
        weights: Array,
        nominal_weights: Array | None = None,
    ) -> tuple[Array, Array]:
        """Standardise the particles and take the log of their weights.

        Args:
            particles: Array
                Particles, shape ``(..., M, particle_dim)``.
            weights: Array
                Per-particle weights summing to one over ``M``, shape
                ``(..., M)``. These drive the token log-weights.
            nominal_weights: Array | None
                Nominal (de-tilted) weights, accepted to mirror the belief
                policy/critic call signature but currently unused — the hook
                for a future second, nominal-weighted pooling head.

        Returns:
            tuple[Array, Array]
                Tokens ``(..., M, particle_dim)`` and log-weights ``(..., M)``.
        """
        del nominal_weights
        tokens = (particles - self.prior_mean) / self.prior_std
        return tokens, jnp.log(weights + 1e-12)


class PoolingEncoder(nnx.Module):
    """Permutation-invariant deep-set reducer over a weighted token set.

    A shared MLP encodes each token from ``tokenizer`` and the encodings are
    weight-pooled — ``sum_i phi(token_i) * exp(log_weight_i)`` — into a
    fixed-size vector. For a history tokenizer the weights are a ``{0, 1}``
    validity mask (a masked sum); for a belief tokenizer they are the
    particle weights (a weighted mean). The unit and its weighting are
    entirely the tokenizer's concern.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        hidden_dim: Sequence[int],
        pooling_dim: int,
        *,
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
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.tokenizer = tokenizer
        self.pooling_dim = int(pooling_dim)
        self.encoder = MLP(
            input_dim=tokenizer.raw_dim,
            hidden_dim=hidden_dim,
            output_dim=pooling_dim,
            rngs=rngs,
        )

    def __call__(self, *raw: Array) -> Array:
        """Encode and weight-pool a batch of token sets.

        Args:
            *raw: Array
                The tokenizer's raw inputs (``observations, designs, mask``
                for history; ``particles, weights`` for belief).

        Returns:
            Array
                Weight-pooled encoding, shape ``(..., pooling_dim)``.
        """
        tokens, log_weights = self.tokenizer(*raw)
        return jnp.sum(self.encoder(tokens) * jnp.exp(log_weights)[..., None], axis=-2)

    def prefix(self, observations: Array, designs: Array) -> Array:
        """Pooled encodings of every history prefix in one pass.

        History-only: with all tokens treated as valid, the running sum over
        the time axis is the pooled encoding of every prefix.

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
        return self.pooling_dim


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
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None]
            log_weights = log_weights[None]

        B, M, D = x.shape
        H = self.num_heads
        Dh = self.head_dim

        x_n = self.norm_x(x)
        q = jnp.broadcast_to(self.seed.value, (B, 1, D))
        q_n = self.norm_q(q)

        Q = self.q_proj(q_n).reshape(B, 1, H, Dh)
        K = self.k_proj(x_n).reshape(B, M, H, Dh)
        V = self.v_proj(x_n).reshape(B, M, H, Dh)

        logits = jnp.einsum("bqhd,bkhd->bhqk", Q, K) / jnp.sqrt(Dh)
        logits = logits + log_weights[:, None, None, :]
        attn = jax.nn.softmax(logits, axis=-1)

        pooled = jnp.einsum("bhqk,bkhd->bqhd", attn, V).reshape(B, 1, D)
        pooled = self.o_proj(pooled)

        out = q + pooled
        out = out + nnx.relu(self.ff(self.norm_ff(out)))
        out = out.squeeze(1)
        if squeeze_batch:
            out = out.squeeze(0)
        return out


class SetEncoder(nnx.Module):
    """Set-Transformer reducer over a weighted token set.

    Projects each token from ``tokenizer`` into the attention space, refines
    the set with a stack of self-attention blocks (attending only over tokens
    with finite log-weight), and pools by multi-head attention with the
    log-weights modulating the pool. A validity mask ``{0, -inf}`` from a
    history tokenizer and continuous ``log`` particle weights from a belief
    tokenizer are the same object here, so one encoder serves both. Inherits
    the WeightedPMA pool's shape limit: at most one leading batch axis.
    """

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
        blocks = [SetAttentionBlock(hidden_dim=hidden_dim, num_heads=num_heads, rngs=rngs) for _ in range(num_blocks)]
        self.blocks = nnx.List(blocks)
        self.final_norm = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.pma = WeightedPMA(hidden_dim=hidden_dim, num_heads=num_heads, rngs=rngs)
        self.output_proj = nnx.Linear(hidden_dim, output_dim, rngs=rngs)

    def __call__(self, *raw: Array) -> Array:
        """Encode and attention-pool a batch of token sets.

        Args:
            *raw: Array
                The tokenizer's raw inputs (``observations, designs, mask``
                for history; ``particles, weights`` for belief).

        Returns:
            Array
                Pooled encoding, shape ``(..., output_dim)``.
        """
        tokens, log_weights = self.tokenizer(*raw)
        x = self.input_proj(tokens)

        valid = jnp.isfinite(log_weights)
        any_valid = valid.any(axis=-1, keepdims=True)
        # Each query attends to finite-weight (valid) tokens. A row with no
        # valid token falls back to attending everywhere, and its pool
        # weights fall back to uniform, so the softmax never sees an all
        # -inf row (which would be NaN).
        key_mask = valid[..., None, None, :]
        attn_mask = jnp.where(any_valid[..., None, None], key_mask, jnp.ones_like(key_mask))

        for block in self.blocks:
            x = block(x, mask=attn_mask)
        x = self.final_norm(x)

        pool_log_weights = jnp.where(any_valid, log_weights, jnp.zeros_like(log_weights))
        pooled = self.pma(x, pool_log_weights)
        return self.output_proj(pooled)

    @property
    def dim(self) -> int:
        return self.output_dim


class MomentsEncoder(nnx.Module):
    r"""Closed-form moment reducer over a weighted token set.

    Summarises the tokens from ``tokenizer`` by their weighted mean,
    standard deviation, and a fixed grid of weighted quantiles (weights are
    ``exp(log_weights)``), then projects the concatenated summary with an
    MLP. Intended for belief clouds via ``BeliefTokenizer``, which already
    standardises the particles, so the moments are prior-standardised.
    """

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
            input_dim=(2 + num_quantiles) * tokenizer.raw_dim,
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
        from rsed.inference.statistics import weighted_quantiles

        mu = jnp.einsum("...m,...md->...d", weights, tokens)
        var = jnp.einsum("...m,...md->...d", weights, (tokens - mu[..., None, :]) ** 2)
        sd = jnp.sqrt(var)

        quants = weighted_quantiles(tokens, weights, self.quantiles)
        quants_flat = quants.reshape(quants.shape[:-2] + (-1,))
        return jnp.concatenate([mu, sd, quants_flat], axis=-1)

    def __call__(self, *raw: Array) -> Array:
        """Encode a batch of token sets via weighted summary statistics.

        Args:
            *raw: Array
                The tokenizer's raw inputs (``particles, weights`` for belief).

        Returns:
            Array
                Encodings, shape ``(..., output_dim)``.
        """
        tokens, log_weights = self.tokenizer(*raw)
        feats = self._summarise(tokens, jnp.exp(log_weights))
        return self.proj(feats)

    @property
    def dim(self) -> int:
        return self.output_dim
