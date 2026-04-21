"""
NNX neural network primitives used by the recurrent and belief policies.
"""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array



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


class BeliefEncoder(nnx.Module):
    """Lightweight attention encoder for SMC belief states.

    Projects particles through a single set-attention block, then aggregates
    with both alpha-tilted and nominal weighted pools. The concatenated pool
    is mapped to ``out_dim`` by a single linear projection.
    """

    def __init__(
        self,
        particle_dim: int,
        hidden_dim: int,
        num_heads: int,
        mlp_hidden: Sequence[int],
        out_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the input projection, set-attention block, and output projection.

        Args:
            particle_dim: int
                Dimensionality of each particle (theta-dim).
            hidden_dim: int
                Feature dimension of the attention block.
            num_heads: int
                Number of attention heads.
            mlp_hidden: Sequence[int]
                Widths of the residual MLP hidden layers inside the
                set-attention block.
            out_dim: int
                Dimensionality of the output encoding.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.particle_dim = particle_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        self.in_proj = nnx.Linear(particle_dim, hidden_dim, rngs=rngs)
        self.block = SetAttentionBlock(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            rngs=rngs,
        )
        self.out_proj = nnx.Linear(2 * hidden_dim, out_dim, rngs=rngs)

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
        x = self.block(x)

        alpha_pool = jnp.einsum("bmd,bm->bd", x, alpha_weights)
        nominal_pool = jnp.einsum("bmd,bm->bd", x, nominal_weights)

        encoding = jnp.concatenate([alpha_pool, nominal_pool], axis=-1)
        return self.out_proj(encoding)

    @property
    def dim(self) -> int:
        return self.out_dim
