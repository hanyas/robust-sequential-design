"""
NNX neural network primitives used by the recurrent and belief policies.
"""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array, random

from rsed.inference.utils import weighted_mean, weighted_quantiles, weighted_variance


class MLP(nnx.Module):
    """Feed-forward network with ReLU activations."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: Sequence[int],
        out_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the dense stack.

        Args:
            in_dim: int
                Input feature dimensionality.
            hidden_sizes: Sequence[int]
                Widths of the hidden layers.
            out_dim: int
                Width of the output layer.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = in_dim
        for h in hidden_sizes:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head = nnx.Linear(d, out_dim, rngs=rngs)

    def __call__(self, x: Array) -> Array:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., in_dim).

        Returns:
            Array
                Output of shape (..., out_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        return self.head(x)


class GaussDecoder(nnx.Module):
    """Maps a hidden state to a Gaussian with a state-dependent mean and a learnable constant log-std."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: Sequence[int],
        out_dim: int,
        *,
        init_log_std: float = 1.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the dense trunk, the mean head, and the learnable log-std parameter.

        Args:
            in_dim: int
                Input feature dimensionality.
            hidden_sizes: Sequence[int]
                Widths of the trunk's hidden layers.
            out_dim: int
                Dimensionality of the Gaussian.
            init_log_std: float
                Initial value of the log-std parameter.
            min_log_std: float
                Lower clamp applied to the log-std.
            max_log_std: float
                Upper clamp applied to the log-std.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = in_dim
        for h in hidden_sizes:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, out_dim, rngs=rngs)
        self.log_std = nnx.Param(jnp.full((out_dim,), float(init_log_std)))

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.out_dim = out_dim

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., in_dim).

        Returns:
            tuple[Array, Array]
                (mean, log_std), each of shape (..., out_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.head_mean(x)

        log_std = jnp.clip(self.log_std.value, self.min_log_std, self.max_log_std)
        log_std = jnp.broadcast_to(log_std, mean.shape)
        return mean, log_std

    @property
    def dim(self) -> int:
        return self.out_dim


class HistoryEncoder(nnx.Module):
    """Recurrent encoder over (observation, design) pairs.

    At each step the observation is concatenated with the previous design,
    passed through a dense stack, then through a stack of GRU cells.
    """

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        hidden_sizes: Sequence[int],
        cell_sizes: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        """Build the dense pre-projection and the GRU cell stack.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            hidden_sizes: Sequence[int]
                Widths of the pre-GRU dense stack.
            cell_sizes: Sequence[int]
                Hidden widths of the stacked GRU cells.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.cell_sizes = tuple(cell_sizes)

        dense = []
        d = obs_dim + design_dim
        for h in hidden_sizes:
            dense.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.dense = nnx.List(dense)

        gru = []
        for size in cell_sizes:
            gru.append(nnx.GRUCell(d, size, rngs=rngs))
            d = size
        self.gru = nnx.List(gru)

    def __call__(
        self,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array]:
        """Advance the recurrent state by one step.

        Args:
            carry: list[Array]
                Per-cell GRU carry, one array per entry in ``cell_sizes``.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array]
                (next_carry, hidden_output). The hidden output has shape
                (..., cell_sizes[-1]).
        """
        y = jnp.concatenate([observation, design], axis=-1)
        for layer in self.dense:
            y = nnx.relu(layer(y))

        next_carry = []
        for cell, c in zip(self.gru, carry):
            new_c, y = cell(c, y)
            next_carry.append(new_c)
        return next_carry, y

    def reset(self, batch_size: int) -> list[Array]:
        """Return a zero-initialised carry for the given batch size.

        Args:
            batch_size: int
                Number of parallel sequences.

        Returns:
            list[Array]
                Zero-initialised GRU carry states.
        """
        return [jnp.zeros((batch_size, size)) for size in self.cell_sizes]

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
                Per-step hidden outputs, shape (T, N, cell_sizes[-1]).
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
        return self.cell_sizes[-1]


class MultiheadAttentionBlock(nnx.Module):
    """Single cross-attention block with a residual MLP and layer normalisation."""

    def __init__(
        self,
        q_dim: int,
        kv_dim: int,
        hidden_dim: int,
        num_heads: int,
        mlp_hidden: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        """Build the attention, layer norms, and residual MLP.

        Args:
            q_dim: int
                Query feature dimensionality.
            kv_dim: int
                Key/value feature dimensionality.
            hidden_dim: int
                Feature dimension for queries, keys, values, and the output.
            num_heads: int
                Number of attention heads.
            mlp_hidden: Sequence[int]
                Widths of the residual MLP hidden layers.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=q_dim,
            in_kv_features=kv_dim,
            qkv_features=hidden_dim,
            out_features=hidden_dim,
            decode=False,
            rngs=rngs,
        )
        self.norm1 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.mlp = MLP(
            in_dim=hidden_dim,
            hidden_sizes=mlp_hidden,
            out_dim=hidden_dim,
            rngs=rngs,
        )
        self.norm2 = nnx.LayerNorm(hidden_dim, rngs=rngs)

    def __call__(self, query: Array, key_value: Array) -> Array:
        att = self.attention(inputs_q=query, inputs_k=key_value, inputs_v=key_value)
        x = self.norm1(query + att)
        y = self.mlp(x)
        return self.norm2(x + y)


class SetAttentionBlock(nnx.Module):
    """Self-attention block over a set of feature vectors."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_hidden: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        """Build the self-attention block.

        Args:
            hidden_dim: int
                Feature dimension.
            num_heads: int
                Number of attention heads.
            mlp_hidden: Sequence[int]
                Widths of the residual MLP hidden layers.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.mab = MultiheadAttentionBlock(
            q_dim=hidden_dim,
            kv_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            rngs=rngs,
        )

    def __call__(self, x: Array) -> Array:
        return self.mab(x, x)


class PoolingByMultiheadAttention(nnx.Module):
    """Pooling-by-multihead-attention (PMA): compresses a set to a fixed number of seeds."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_seeds: int,
        mlp_hidden: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        """Build the seed vectors and the pooling attention block.

        Args:
            hidden_dim: int
                Feature dimension.
            num_heads: int
                Number of attention heads.
            num_seeds: int
                Number of learned seed vectors to pool into.
            mlp_hidden: Sequence[int]
                Widths of the residual MLP hidden layers.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.num_seeds = num_seeds
        self.hidden_dim = hidden_dim
        key = rngs.params()
        self.seeds = nnx.Param(0.02 * random.normal(key, (num_seeds, hidden_dim)))
        self.mab = MultiheadAttentionBlock(
            q_dim=hidden_dim,
            kv_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            rngs=rngs,
        )

    def __call__(self, x: Array) -> Array:
        batch_size = x.shape[0]
        seeds = jnp.broadcast_to(
            self.seeds.value[None, ...],
            (batch_size, self.num_seeds, self.hidden_dim),
        )
        return self.mab(seeds, x)


class BeliefEncoder(nnx.Module):
    """Set-transformer encoder for SMC belief states.

    Projects particle features through a stack of set-attention blocks, then
    aggregates via a PMA pooling, alpha- and nominal-weighted poolings of the
    attended features, and a summary of weighted moments and quantiles of the
    raw particles. The concatenation is passed through a final MLP.
    """

    _NUM_QUANTILES: int = 5

    def __init__(
        self,
        particle_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_seeds: int,
        num_blocks: int,
        mlp_hidden: Sequence[int],
        out_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the input projection, set-attention trunk, PMA pooling, and output MLP.

        Args:
            particle_dim: int
                Dimensionality of each particle (theta-dim).
            hidden_dim: int
                Feature dimension throughout the transformer.
            num_heads: int
                Number of attention heads.
            num_seeds: int
                Number of PMA seed vectors.
            num_blocks: int
                Number of set-attention blocks.
            mlp_hidden: Sequence[int]
                Widths of the residual MLP hidden layers and the output MLP.
            out_dim: int
                Dimensionality of the output encoding.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.particle_dim = particle_dim
        self.hidden_dim = hidden_dim
        self.num_seeds = num_seeds
        self.out_dim = out_dim

        self.in_proj = nnx.Linear(particle_dim, hidden_dim, rngs=rngs)

        blocks = [
            SetAttentionBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_hidden=mlp_hidden,
                rngs=rngs,
            )
            for _ in range(num_blocks)
        ]
        self.blocks = nnx.List(blocks)

        self.pma = PoolingByMultiheadAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_seeds=num_seeds,
            mlp_hidden=mlp_hidden,
            rngs=rngs,
        )

        # Per-sample summary layout (see __call__):
        #   alpha_mean, nominal_mean        -> 2 * particle_dim
        #   alpha_var,  nominal_var         -> 2 * particle_dim
        #   alpha_q,    nominal_q  (5 each) -> 2 * _NUM_QUANTILES * particle_dim
        summary_dim = (4 + 2 * self._NUM_QUANTILES) * particle_dim
        encoding_dim = (2 + num_seeds) * hidden_dim + summary_dim

        self.out_mlp = MLP(
            in_dim=encoding_dim,
            hidden_sizes=mlp_hidden,
            out_dim=out_dim,
            rngs=rngs,
        )

    def __call__(
        self,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        """Encode a batch of weighted particle clouds into fixed-size vectors.

        Args:
            particles: Array
                Particles, shape (B, M, particle_dim).
            alpha_weights: Array
                Alpha-tilted weights, shape (B, M).
            nominal_weights: Array
                Nominal weights, shape (B, M).

        Returns:
            Array
                Encodings, shape (B, out_dim).
        """
        x = self.in_proj(particles)
        for block in self.blocks:
            x = block(x)

        pooled = self.pma(x).reshape((x.shape[0], -1))
        alpha_pool = jnp.einsum("bmd,bm->bd", x, alpha_weights)
        nominal_pool = jnp.einsum("bmd,bm->bd", x, nominal_weights)

        alpha_mean = weighted_mean(particles, alpha_weights)
        nominal_mean = weighted_mean(particles, nominal_weights)
        alpha_var = weighted_variance(particles, alpha_weights)
        nominal_var = weighted_variance(particles, nominal_weights)

        quantiles = jnp.array([0.1, 0.25, 0.5, 0.75, 0.95])
        alpha_q = weighted_quantiles(particles, alpha_weights, quantiles)
        nominal_q = weighted_quantiles(particles, nominal_weights, quantiles)

        summary = jnp.concatenate(
            [
                alpha_mean,
                nominal_mean,
                alpha_var,
                nominal_var,
                alpha_q.reshape((alpha_q.shape[0], -1)),
                nominal_q.reshape((nominal_q.shape[0], -1)),
            ],
            axis=-1,
        )

        encoding = jnp.concatenate([alpha_pool, nominal_pool, pooled, summary], axis=-1)
        return self.out_mlp(encoding)

    @property
    def dim(self) -> int:
        return self.out_dim
