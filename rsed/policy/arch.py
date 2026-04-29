"""
NNX neural network primitives used by the recurrent and belief policies.
"""

from __future__ import annotations

from typing import Sequence

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp

from rsed.inference.utils import weighted_quantiles


class Normalizer(nnx.Module):
    """Constant per-dim affine layer mapping ``[low, high] -> [-1, 1]``.

    ``forward(x) = (x - center) / half_span`` and
    ``inverse(y) = center + y * half_span``, where ``center = (low + high) / 2``
    and ``half_span = (high - low) / 2``. Bounds are stored as ``nnx.data``
    leaves — non-trainable but tracked in the pytree so they ride with the
    module under jit and are invisible to an ``nnx.Param``-keyed optimiser.
    """

    def __init__(self, low: Array, high: Array):
        low = jnp.asarray(low)
        high = jnp.asarray(high)
        self.center = nnx.data(0.5 * (low + high))
        self.half_span = nnx.data(0.5 * (high - low))

    def __call__(self, x: Array) -> Array:
        return (x - self.center) / self.half_span

    def inverse(self, y: Array) -> Array:
        return self.center + y * self.half_span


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


class GaussDecoder(nnx.Module):
    """Maps a hidden state to a Gaussian with a state-independent log-std.

    Shared dense trunk + a single ``Linear`` mean head. The log-std is one
    learnable ``Param`` vector shared across all inputs, clamped to
    ``[min_log_std, max_log_std]`` after lookup. See
    ``MultiHeadGaussDecoder`` for the state-dependent variant.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the dense trunk, the mean head, and the log-std parameterisation.

        Args:
            input_dim: int
                Input feature dimensionality.
            hidden_dim: Sequence[int]
                Widths of the trunk's hidden layers.
            output_dim: int
                Dimensionality of the Gaussian.
            init_log_std: float
                Initial value of ``log_std``. For state-dependent mode
                this is used as the bias initialisation of the log-std head.
            min_log_std: float
                Lower clamp applied to the log-std.
            max_log_std: float
                Upper clamp applied to the log-std.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = input_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, output_dim, rngs=rngs)
        self.log_std = nnx.Param(jnp.full((output_dim,), float(init_log_std)))

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.output_dim = output_dim

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            tuple[Array, Array]
                (mean, log_std), each of shape (..., output_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.head_mean(x)

        log_std = jnp.clip(self.log_std.value, self.min_log_std, self.max_log_std)
        log_std = jnp.broadcast_to(log_std, mean.shape)
        return mean, log_std

    @property
    def dim(self) -> int:
        return self.output_dim


class MultiHeadGaussDecoder(nnx.Module):
    """Maps a hidden state to a Gaussian with a state-dependent log-std.

    Same shared-trunk shape as ``GaussDecoder`` but with two ``Linear``
    heads on top: one for the mean, one for the log-std. The log-std head
    bias is initialised to ``init_log_std``, so with the kernel near zero
    the initial std is ``exp(init_log_std)`` regardless of input. The
    log-std is clamped to ``[min_log_std, max_log_std]``. Mirrors the
    two-headed parameterisation of RL-BOED's
    ``GaussianMLPTwoHeadedModule``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the dense trunk and the (mean, log-std) heads.

        Args:
            input_dim: int
                Input feature dimensionality.
            hidden_dim: Sequence[int]
                Widths of the trunk's hidden layers.
            output_dim: int
                Dimensionality of the Gaussian.
            init_log_std: float
                Bias initialisation for the log-std head.
            min_log_std: float
                Lower clamp applied to the log-std.
            max_log_std: float
                Upper clamp applied to the log-std.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = input_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, output_dim, rngs=rngs)
        self.head_log_std = nnx.Linear(
            d,
            output_dim,
            bias_init=nnx.initializers.constant(float(init_log_std)),
            rngs=rngs,
        )

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.output_dim = output_dim

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            tuple[Array, Array]
                (mean, log_std), each of shape (..., output_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.head_mean(x)
        log_std = jnp.clip(self.head_log_std(x), self.min_log_std, self.max_log_std)
        return mean, log_std

    @property
    def dim(self) -> int:
        return self.output_dim


class EntropyMult(nnx.Module):
    """Learnable scalar SAC entropy multiplier, log-parameterised.

    State-only module wrapping a single ``Param`` ``log_value``; the
    multiplier itself is recovered as ``exp(log_value)`` via the ``value``
    property. Optimising in log-space keeps the multiplier strictly
    positive and produces well-scaled gradients for the SAC v2 dual
    update.
    """

    def __init__(self, init_value: float = 1.0):
        self.log_value = nnx.Param(jnp.asarray(jnp.log(init_value), dtype=jnp.float32))

    @property
    def value(self) -> Array:
        return jnp.exp(self.log_value.value)


class GruHistoryEncoder(nnx.Module):
    """Recurrent encoder over (observation, design) pairs.

    At each step the observation is concatenated with the previous design,
    passed through a dense stack, then through a stack of GRU cells.
    """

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


class PooledHistoryEncoder(nnx.Module):
    """Permutation-invariant deep-set encoder over (design, observation) history pairs.

    Each (design, observation) pair is encoded by a shared per-pair MLP. The
    per-pair encodings are masked and sum-pooled across the time axis to yield
    a fixed-size history representation. Permutation-invariant by construction:
    the order of past pairs does not affect the output.

    Mirrors the encoder used by iDAD (Foster et al., 2021) and RL-BOED's
    ``AdaptiveTanhGaussianPolicy``: per-pair MLP + masked sum-pool, no
    attention or recurrence. The pair-level MLP can learn arbitrary sufficient
    statistics; sum-pool combines them additively, the same shape as
    log-likelihood accumulation under exchangeable observations.
    """

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        hidden_dim: Sequence[int],
        pooling_dim: int,
        *,
        normalizer: Normalizer | None = None,
        rngs: nnx.Rngs,
    ):
        """Build the per-pair MLP and optionally store an obs normaliser.

        Args:
            obs_dim: int
                Observation dimensionality at each step.
            design_dim: int
                Design dimensionality at each step.
            hidden_dim: Sequence[int]
                Widths of the per-pair MLP's hidden layers.
            pooling_dim: int
                Width of the per-pair output and the pooled history vector.
            normalizer: Normalizer | None
                Constant per-dim affine layer applied to observations before
                the per-pair MLP. ``None`` disables observation rescaling.
                Designs are passed through unchanged (they already lie in
                ``[-1, 1]^design_dim`` from the policy's Tanh squash).
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.pooling_dim = int(pooling_dim)
        self.normalizer = normalizer
        self.encoder = MLP(
            input_dim=obs_dim + design_dim,
            hidden_dim=hidden_dim,
            output_dim=pooling_dim,
            rngs=rngs,
        )

    def encode(self, observations: Array, designs: Array) -> Array:
        """Per-pair encoding without pooling.

        Args:
            observations: Array
                Per-pair observations, shape ``(..., obs_dim)``.
            designs: Array
                Per-pair designs, shape ``(..., design_dim)``.

        Returns:
            Array
                Per-pair encodings, shape ``(..., pooling_dim)``.
        """
        if self.normalizer is not None:
            observations = self.normalizer(observations)
        pair = jnp.concatenate([designs, observations], axis=-1)
        return self.encoder(pair)

    def __call__(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Encode and sum-pool a batch of variable-length history pairs.

        Args:
            observations: Array
                Outcome observations, shape ``(..., T, obs_dim)``.
            designs: Array
                Chosen designs, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``. 1.0 for valid
                pairs, 0.0 for padded slots.

        Returns:
            Array
                Sum-pooled history encoding, shape ``(..., pooling_dim)``.
        """
        per_pair = self.encode(observations, designs)
        return jnp.sum(per_pair * mask[..., None], axis=-2)

    @property
    def dim(self) -> int:
        return self.pooling_dim


class SetAttentionBlock(nnx.Module):
    """Pre-norm self-attention block over a set of feature vectors.

    Applies layer-normalised multihead self-attention with a residual connection,
    followed by a layer-normalised row-wise feedforward with another residual.
    The feedforward is a single ``Linear + ReLU``, matching the ``rFF`` used in
    the Set Transformer reference implementation (Lee et al., 2019).
    """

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
        self.ff = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)

    def __call__(self, x: Array, mask: Array | None = None) -> Array:
        normed = self.norm1(x)
        x = x + self.attention(normed, mask=mask)
        x = x + nnx.relu(self.ff(self.norm2(x)))
        return x


class WeightedPMA(nnx.Module):
    r"""Pooling by Multi-head Attention with importance-weight modulation.

    A single learnable seed vector $s \in \mathbb{R}^d$ cross-attends to the
    set features. Attention logits are augmented with $\log w_i$ so that
    elements with negligible importance weight contribute negligibly to the
    pooled output:

    $$
        \text{attn}_i \;\propto\; \exp\!\big( q^\top k_i / \sqrt{d_h} \,+\, \log w_i \big)
        \;=\; w_i \cdot \exp\!\big(q^\top k_i / \sqrt{d_h}\big).
    $$

    Pre-norm + residual + row-wise feed-forward, matching the PMA block of
    the Set Transformer (Lee et al., 2019).
    """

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


class MCBeliefEncoder(nnx.Module):
    """Set-Transformer encoder for weighted SMC belief states.

    Particles are projected to ``hidden_dim`` and contextualised by a stack of
    self-attention blocks (symmetric in particle index, no weight info). Two
    weight-aware ``WeightedPMA`` heads then aggregate the contextualised
    particles using the alpha-tilted and nominal weights respectively, giving
    the policy access to both the risk-tilted and risk-neutral views of the
    posterior. The two pooled vectors are concatenated and projected to
    ``output_dim``.

    Replaces the earlier sum-pool aggregator with the textbook Set-Transformer
    recipe (Lee et al., 2019, Sec. 3.2): SAB stack for contextualisation,
    PMA for aggregation. Importance weights enter only at PMA, which is the
    aggregation step.
    """

    def __init__(
        self,
        particle_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_blocks: int,
        output_dim: int,
        prior_mean: Array,
        prior_std: Array,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the input projection, SAB stack, two PMA heads, and output projection.

        Args:
            particle_dim: int
                Dimensionality of each particle (theta-dim).
            hidden_dim: int
                Feature dimension of the attention blocks.
            num_heads: int
                Number of attention heads.
            num_blocks: int
                Number of stacked self-attention (SAB) blocks before the PMA pool.
            output_dim: int
                Dimensionality of the output encoding.
            prior_mean: Array
                Per-dim location used to centre particles before projection,
                shape ``(particle_dim,)``.
            prior_std: Array
                Per-dim scale used to standardise particles before projection,
                shape ``(particle_dim,)``.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.particle_dim = particle_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.prior_mean = nnx.data(jnp.asarray(prior_mean))
        self.prior_std = nnx.data(jnp.asarray(prior_std))

        self.input_proj = nnx.Linear(particle_dim, hidden_dim, rngs=rngs)

        blocks = [
            SetAttentionBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                rngs=rngs,
            )
            for _ in range(num_blocks)
        ]
        self.blocks = nnx.List(blocks)
        self.final_norm = nnx.LayerNorm(hidden_dim, rngs=rngs)

        self.alpha_pma = WeightedPMA(hidden_dim=hidden_dim, num_heads=num_heads, rngs=rngs)
        self.nominal_pma = WeightedPMA(hidden_dim=hidden_dim, num_heads=num_heads, rngs=rngs)

        self.output_proj = nnx.Linear(hidden_dim, output_dim, rngs=rngs)

    def __call__(
        self,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        r"""Encode a batch of weighted particle clouds into fixed-size vectors.

        Args:
            particles: Array
                Particles, shape ``(B, M, particle_dim)``.
            alpha_weights: Array
                Alpha-tilted weights, shape ``(B, M)``. Treated as
                $w_\alpha^{(i)} \in [0, 1]$ summing to one along the M axis.
            nominal_weights: Array
                Nominal weights, shape ``(B, M)``, same convention.

        Returns:
            Array
                Encodings, shape ``(B, output_dim)``.
        """
        particles_n = (particles - self.prior_mean) / self.prior_std
        x = self.input_proj(particles_n)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)

        log_w_alpha = jnp.log(alpha_weights + 1e-12)
        alpha_pool = self.alpha_pma(x, log_w_alpha)
        return self.output_proj(alpha_pool)

    @property
    def dim(self) -> int:
        return self.output_dim


class MomentsBeliefEncoder(nnx.Module):
    r"""Closed-form summary encoder for weighted SMC belief states.

    For each of the $\alpha$-tilted and nominal posteriors, computes the
    weighted mean, weighted std, and weighted quantiles of the particles
    (default 10/50/95 percentiles). Means and quantiles live on the same
    scale as the particles, so they are centred and scaled by the prior:
    ``(x - prior_mean) / prior_std``. The std is invariant under shift, so
    only the scale is applied: ``std / prior_std``. The concatenated feature
    vector is mapped to ``output_dim`` by a ReLU MLP.

    Cheaper and lighter than the attention-based ``MCBeliefEncoder``;
    appropriate when a few weighted summary statistics already capture the
    decision-relevant content of the posterior.
    """

    def __init__(
        self,
        particle_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        prior_mean: Array,
        prior_std: Array,
        quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.95),
        *,
        rngs: nnx.Rngs,
    ):
        """Build the prior buffers, fix the quantile grid, and assemble the MLP.

        Args:
            particle_dim: int
                Dimensionality of each particle (theta-dim).
            hidden_dim: Sequence[int]
                Widths of the projection MLP's hidden layers.
            output_dim: int
                Dimensionality of the output encoding.
            prior_mean: Array
                Per-dim location used to centre means and quantiles, shape
                ``(particle_dim,)``.
            prior_std: Array
                Per-dim scale used to standardise means, stds, and quantiles,
                shape ``(particle_dim,)``.
            quantiles: Sequence[float]
                Quantile probabilities to extract per-dim from each posterior.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.particle_dim = particle_dim
        self.output_dim = output_dim

        self.prior_mean = nnx.data(jnp.asarray(prior_mean))
        self.prior_std = nnx.data(jnp.asarray(prior_std))
        self.quantiles = nnx.data(jnp.asarray(quantiles))

        num_quantiles = self.quantiles.shape[0]
        self.proj = MLP(
            input_dim=(2 + num_quantiles) * particle_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            rngs=rngs,
        )

    def _summarise(self, particles: Array, weights: Array) -> Array:
        """Return per-belief features ``[mu, sd, quantiles]`` standardised by the prior.

        Args:
            particles: Array
                Particles, shape ``(B, M, particle_dim)``.
            weights: Array
                Per-particle weights summing to one over the ``M`` axis,
                shape ``(B, M)``.

        Returns:
            Array
                Features of shape ``(B, (2 + num_quantiles) * particle_dim)``.
        """
        particles_n = (particles - self.prior_mean) / self.prior_std

        mu = jnp.einsum("...m,...md->...d", weights, particles_n)
        var = jnp.einsum("...m,...md->...d", weights, (particles_n - mu[..., None, :]) ** 2)
        sd = jnp.sqrt(var)

        quants = weighted_quantiles(particles_n, weights, self.quantiles)
        quants_flat = quants.reshape(quants.shape[:-2] + (-1,))
        return jnp.concatenate([mu, sd, quants_flat], axis=-1)

    def __call__(
        self,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        r"""Encode a batch of weighted particle clouds via summary statistics.

        Args:
            particles: Array
                Particles, shape ``(B, M, particle_dim)``.
            alpha_weights: Array
                Alpha-tilted weights, shape ``(B, M)``.
            nominal_weights: Array
                Nominal weights, shape ``(B, M)``.

        Returns:
            Array
                Encodings, shape ``(B, output_dim)``.
        """
        feats = self._summarise(particles, alpha_weights)
        return self.proj(feats)

    @property
    def dim(self) -> int:
        return self.output_dim
