"""History-conditioned flow proposals."""

from __future__ import annotations

from typing import Sequence

from distrax import Bijector
from distrax import MultivariateNormalDiag
from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp

from rsed.arch import PooledTransitionEncoder


class _CouplingConditioner(nnx.Module):
    """Context-conditioned affine-coupling parameter network."""

    def __init__(
        self,
        param_dim: int,
        context_dim: int,
        hidden_dim: Sequence[int],
        *,
        init_log_scale: float,
        log_scale_clip: float,
        rngs: nnx.Rngs,
    ):
        layers = []
        d = param_dim + context_dim
        for h in hidden_dim:
            layers.append(nnx.Linear(d, h, rngs=rngs))
            d = h
        self.layers = nnx.List(layers)
        self.head = nnx.Linear(
            in_features=d,
            out_features=2 * param_dim,
            bias_init=nnx.initializers.constant(0.0),
            rngs=rngs,
        )
        self.context_dim = int(context_dim)
        self.init_log_scale = float(init_log_scale)
        self.log_scale_clip = float(log_scale_clip)

    def __call__(self, masked_x: Array, context: Array) -> tuple[Array, Array]:
        context = jnp.broadcast_to(context, masked_x.shape[:-1] + (self.context_dim,))
        x = jnp.concatenate([masked_x, context], axis=-1)
        for layer in self.layers:
            x = jax.nn.silu(layer(x))
        shift, raw_log_scale = jnp.split(self.head(x), 2, axis=-1)
        log_scale = self.init_log_scale + self.log_scale_clip * jnp.tanh(raw_log_scale / self.log_scale_clip)
        return shift, log_scale


class _ConditionalCoupling(nnx.Module):
    """One context-conditioned masked affine-coupling layer.

    Masked coordinates (``mask`` True) pass through unchanged and feed the
    conditioner; the rest are affine-transformed by the predicted shift and
    log-scale. The affine map is inlined rather than routed through a
    per-call ``distrax.MaskedCoupling`` to keep the traced graph small.
    """

    def __init__(self, mask: Array, conditioner: _CouplingConditioner):
        self.mask = nnx.data(jnp.asarray(mask, dtype=bool))
        self.conditioner = conditioner

    def forward_and_log_det(self, x: Array, context: Array) -> tuple[Array, Array]:
        shift, log_scale = self.conditioner(jnp.where(self.mask, x, 0.0), context)
        y = jnp.where(self.mask, x, x * jnp.exp(log_scale) + shift)
        log_det = jnp.sum(jnp.where(self.mask, 0.0, log_scale), axis=-1)
        return y, log_det

    def inverse_and_log_det(self, y: Array, context: Array) -> tuple[Array, Array]:
        shift, log_scale = self.conditioner(jnp.where(self.mask, y, 0.0), context)
        x = jnp.where(self.mask, y, (y - shift) * jnp.exp(-log_scale))
        log_det = jnp.sum(jnp.where(self.mask, 0.0, -log_scale), axis=-1)
        return x, log_det


class HistoryFlowProposal(nnx.Module):
    """History-conditioned normalizing-flow proposal over theta."""

    def __init__(
        self,
        encoder: PooledTransitionEncoder,
        hidden_dim: Sequence[int],
        param_dim: int,
        loc: Array,
        scale: Array,
        *,
        num_layers: int = 6,
        conditioner_hidden: Sequence[int] = (256, 256),
        bijector: Bijector | None = None,
        init_log_scale: float = 0.0,
        log_scale_clip: float = 3.0,
        rngs: nnx.Rngs,
    ):
        """Create a normalizing-flow head on top of a transition-history encoder.

        Args:
            encoder: PooledTransitionEncoder
                Transition-history encoder.
            hidden_dim: Sequence[int]
                Hidden layer widths after the encoder.
            param_dim: int
                Parameter dimension.
            loc: Array
                Location used to standardise flow coordinates.
            scale: Array
                Scale used to standardise flow coordinates.
            num_layers: int
                Number of affine coupling layers.
            conditioner_hidden: Sequence[int]
                Hidden widths for coupling conditioners.
            bijector: Bijector | None
                Optional map from unconstrained parameters to theta.
            init_log_scale: float
                Initial coupling log-scale offset.
            log_scale_clip: float
                Coupling log-scale clipping range.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = encoder.dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.encoder = encoder
        self.hidden = nnx.List(hidden)
        self.param_dim = int(param_dim)
        self.context_dim = int(d)
        self.loc = nnx.data(jnp.asarray(loc))
        self.scale = nnx.data(jnp.asarray(scale))
        self.bijector = nnx.data(bijector)

        base_mask = (jnp.arange(self.param_dim) % 2) == 0
        layers = []
        for i in range(num_layers):
            mask = base_mask if i % 2 == 0 else ~base_mask
            layers.append(
                _ConditionalCoupling(
                    mask=mask,
                    conditioner=_CouplingConditioner(
                        param_dim=self.param_dim,
                        context_dim=self.context_dim,
                        hidden_dim=conditioner_hidden,
                        init_log_scale=init_log_scale,
                        log_scale_clip=log_scale_clip,
                        rngs=rngs,
                    ),
                )
            )
        self.layers = nnx.List(layers)

    @property
    def dim(self) -> int:
        return self.param_dim

    def _features_from_pool(self, x: Array) -> Array:
        for layer in self.hidden:
            x = jax.nn.silu(layer(x))
        return x

    def _features(self, observations: Array, designs: Array, mask: Array) -> Array:
        return self._features_from_pool(self.encoder(observations, designs, mask))

    def _prefix_features(self, observations: Array, designs: Array) -> Array:
        return self._features_from_pool(self.encoder.prefix_pool(observations, designs))

    def _base(self) -> MultivariateNormalDiag:
        return MultivariateNormalDiag(
            loc=jnp.zeros(self.param_dim),
            scale_diag=jnp.ones(self.param_dim),
        )

    def _forward_and_log_det(self, z: Array, context: Array) -> tuple[Array, Array]:
        x = z
        log_det = jnp.zeros(z.shape[:-1])
        for layer in self.layers:
            x, inc = layer.forward_and_log_det(x, context)
            log_det = log_det + inc
        return x, log_det

    def _inverse_and_log_det(self, x: Array, context: Array) -> tuple[Array, Array]:
        z = x
        log_det = jnp.zeros(x.shape[:-1])
        for layer in reversed(self.layers):
            z, inc = layer.inverse_and_log_det(z, context)
            log_det = log_det + inc
        return z, log_det

    def _standardize(self, theta: Array) -> tuple[Array, Array]:
        if self.bijector is None:
            unconstrained = theta
            bijector_log_det = jnp.zeros(theta.shape[:-1])
        else:
            unconstrained, bijector_log_det = self.bijector.inverse_and_log_det(theta)

        x = (unconstrained - self.loc) / self.scale
        scale_log_det = -jnp.sum(jnp.log(jnp.abs(self.scale)))
        return x, bijector_log_det + scale_log_det

    def _unstandardize(self, x: Array) -> tuple[Array, Array]:
        unconstrained = self.loc + self.scale * x
        scale_log_det = jnp.sum(jnp.log(jnp.abs(self.scale)))
        if self.bijector is None:
            return unconstrained, scale_log_det + jnp.zeros(x.shape[:-1])
        theta, bijector_log_det = self.bijector.forward_and_log_det(unconstrained)
        return theta, scale_log_det + bijector_log_det

    def _log_prob_from_features(self, theta: Array, features: Array) -> Array:
        x, standardize_log_det = self._standardize(theta)
        batch_shape = jnp.broadcast_shapes(x.shape[:-1], features.shape[:-1])
        x = jnp.broadcast_to(x, batch_shape + (self.param_dim,))
        features = jnp.broadcast_to(features, batch_shape + (self.context_dim,))
        standardize_log_det = jnp.broadcast_to(standardize_log_det, batch_shape)
        z, inverse_log_det = self._inverse_and_log_det(x, features)
        return self._base().log_prob(z) + inverse_log_det + standardize_log_det

    def prefix_log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
    ) -> Array:
        """Score theta under every prefix proposal.

        Args:
            theta: Array
                Parameter value, shape ``(..., param_dim)``.
            observations: Array
                Observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.

        Returns:
            Array
                Prefix log-probabilities, shape ``(..., T)``.
        """
        return self._log_prob_from_features(theta, self._prefix_features(observations, designs))

    def log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Score theta under one masked-history proposal.

        Args:
            theta: Array
                Parameter values, shape ``(..., param_dim)``.
            observations: Array
                Observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Valid-transition mask, shape ``(..., T)``.

        Returns:
            Array
                Proposal log-probabilities.
        """
        return self._log_prob_from_features(theta, self._features(observations, designs, mask))

    def sample_and_log_prob(
        self,
        rng_key: Array,
        num_samples: int,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[Array, Array]:
        """Sample from one masked-history proposal and return log-probs.

        Args:
            rng_key: Array
                Random key.
            num_samples: int
                Number of samples.
            observations: Array
                Observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Valid-transition mask, shape ``(..., T)``.

        Returns:
            tuple[Array, Array]
                Samples and their proposal log-probabilities.
        """
        features = self._features(observations, designs, mask)
        z, base_log_prob = self._base().sample_and_log_prob(
            seed=rng_key,
            sample_shape=(num_samples,),
        )
        x, flow_log_det = self._forward_and_log_det(z, features)
        theta, output_log_det = self._unstandardize(x)
        return theta, base_log_prob - flow_log_det - output_log_det
