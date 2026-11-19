"""Proposal density heads mapping pooled history features to a theta distribution."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import MultivariateNormalTri
from distrax import Transformed
from flax import nnx
from jax import Array


class GaussProposalHead(nnx.Module):
    """Gaussian proposal density over theta given pooled history features."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: Sequence[int],
        param_dim: int,
        loc: Array,
        scale: Array,
        *,
        bijector: Bijector | None = None,
        full_covariance: bool = True,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the feature trunk and the Gaussian output heads.

        Args:
            in_dim: int
                Width of the pooled encoder features fed to the head.
            hidden_dim: Sequence[int]
                Hidden layer widths of the feature trunk.
            param_dim: int
                Parameter dimension.
            loc: Array
                Location used to standardise the Gaussian head.
            scale: Array
                Scale used to standardise the Gaussian head.
            bijector: Bijector | None
                Optional map from unconstrained parameters to theta.
            full_covariance: bool
                Whether to use a full Cholesky covariance.
            init_log_std: float
                Initial log-standard-deviation head bias.
            min_log_std: float
                Lower log-standard-deviation clamp.
            max_log_std: float
                Upper log-standard-deviation clamp.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = in_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, param_dim, rngs=rngs)
        self.head_log_std = nnx.Linear(
            in_features=d,
            out_features=param_dim,
            bias_init=nnx.initializers.constant(float(init_log_std)),
            rngs=rngs,
        )
        if full_covariance:
            self.head_tril = nnx.Linear(d, param_dim * (param_dim - 1) // 2, rngs=rngs)
        else:
            self.head_tril = None

        self.loc = nnx.data(jnp.asarray(loc))
        self.scale = nnx.data(jnp.asarray(scale))
        self.bijector = nnx.data(bijector)

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.param_dim = int(param_dim)

    @property
    def dim(self) -> int:
        """Parameter dimension of the proposal."""
        return self.param_dim

    def dist(self, pooled: Array):
        """Return the proposal distribution for pooled history features.

        Args:
            pooled: Array
                Pooled encoder features, shape ``(..., in_dim)``.

        Returns:
            distrax.Distribution
                Proposal distribution over theta.
        """
        x = pooled
        for layer in self.hidden:
            x = nnx.relu(layer(x))

        batch_shape = x.shape[:-1]
        dim = self.param_dim
        mean = self.loc + self.scale * self.head_mean(x)
        log_std = jnp.clip(
            self.head_log_std(x),
            self.min_log_std,
            self.max_log_std,
        )
        std = jnp.exp(log_std)

        if self.head_tril is None:
            base = MultivariateNormalDiag(loc=mean, scale_diag=self.scale * std)
        else:
            rows, cols = jnp.tril_indices(dim, k=-1)
            tril = jnp.zeros((*batch_shape, dim, dim))
            tril = tril.at[..., rows, cols].set(self.head_tril(x))
            tril = tril.at[..., jnp.arange(dim), jnp.arange(dim)].set(std)
            base = MultivariateNormalTri(loc=mean, scale_tri=self.scale[:, None] * tril)

        if self.bijector is None:
            return base
        return Transformed(distribution=base, bijector=self.bijector)

    def log_prob(self, theta: Array, pooled: Array) -> Array:
        """Score theta under the proposal at pooled features.

        Args:
            theta: Array
                Parameter values, shape ``(..., param_dim)``.
            pooled: Array
                Pooled encoder features, shape ``(..., in_dim)``.

        Returns:
            Array
                Proposal log-probabilities.
        """
        return self.dist(pooled).log_prob(theta)

    def sample_and_log_prob(
        self,
        rng_key: Array,
        num_samples: int,
        pooled: Array,
    ) -> tuple[Array, Array]:
        """Sample from the proposal at pooled features and return log-probs.

        Args:
            rng_key: Array
                Random key.
            num_samples: int
                Number of samples.
            pooled: Array
                Pooled encoder features, shape ``(..., in_dim)``.

        Returns:
            tuple[Array, Array]
                Samples and their proposal log-probabilities.
        """
        return self.dist(pooled).sample_and_log_prob(seed=rng_key, sample_shape=(num_samples,))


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
        """Build the conditioner MLP and its shift and log-scale output layer."""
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
        """Return the shift and soft-clipped log-scale for the masked input and context."""
        context = jnp.broadcast_to(context, masked_x.shape[:-1] + (self.context_dim,))
        x = jnp.concatenate([masked_x, context], axis=-1)
        for layer in self.layers:
            x = jax.nn.silu(layer(x))
        shift, raw_log_scale = jnp.split(self.head(x), 2, axis=-1)
        log_scale = self.init_log_scale + self.log_scale_clip * jnp.tanh(raw_log_scale / self.log_scale_clip)
        return shift, log_scale


class _ConditionalCoupling(nnx.Module):
    """One context-conditioned masked affine-coupling layer."""

    def __init__(self, mask: Array, conditioner: _CouplingConditioner):
        """Store the coupling mask and its conditioner."""
        self.mask = nnx.data(jnp.asarray(mask, dtype=bool))
        self.conditioner = conditioner

    def forward_and_log_det(self, x: Array, context: Array) -> tuple[Array, Array]:
        """Affinely transform the unmasked coordinates and return the log-determinant."""
        shift, log_scale = self.conditioner(jnp.where(self.mask, x, 0.0), context)
        y = jnp.where(self.mask, x, x * jnp.exp(log_scale) + shift)
        log_det = jnp.sum(jnp.where(self.mask, 0.0, log_scale), axis=-1)
        return y, log_det

    def inverse_and_log_det(self, y: Array, context: Array) -> tuple[Array, Array]:
        """Invert the coupling and return the log-determinant of the inverse."""
        shift, log_scale = self.conditioner(jnp.where(self.mask, y, 0.0), context)
        x = jnp.where(self.mask, y, (y - shift) * jnp.exp(-log_scale))
        log_det = jnp.sum(jnp.where(self.mask, 0.0, -log_scale), axis=-1)
        return x, log_det


class FlowProposalHead(nnx.Module):
    """Normalizing-flow proposal density over theta given pooled history features."""

    def __init__(
        self,
        in_dim: int,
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
        """Build the feature trunk and the affine-coupling flow.

        Args:
            in_dim: int
                Width of the pooled encoder features fed to the head.
            hidden_dim: Sequence[int]
                Hidden layer widths of the feature trunk.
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
        d = in_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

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
        """Parameter dimension of the proposal."""
        return self.param_dim

    def _features(self, pooled: Array) -> Array:
        """Feature-trunk encoding of the pooled history features."""
        x = pooled
        for layer in self.hidden:
            x = jax.nn.silu(layer(x))
        return x

    def _base(self) -> MultivariateNormalDiag:
        """Standard-normal base distribution of the flow."""
        return MultivariateNormalDiag(
            loc=jnp.zeros(self.param_dim),
            scale_diag=jnp.ones(self.param_dim),
        )

    def _forward_and_log_det(self, z: Array, context: Array) -> tuple[Array, Array]:
        """Push base samples through every coupling layer, with the log-determinant."""
        x = z
        log_det = jnp.zeros(z.shape[:-1])
        for layer in self.layers:
            x, inc = layer.forward_and_log_det(x, context)
            log_det = log_det + inc
        return x, log_det

    def _inverse_and_log_det(self, x: Array, context: Array) -> tuple[Array, Array]:
        """Pull standardised flow coordinates back to the base through every coupling layer."""
        z = x
        log_det = jnp.zeros(x.shape[:-1])
        for layer in reversed(self.layers):
            z, inc = layer.inverse_and_log_det(z, context)
            log_det = log_det + inc
        return z, log_det

    def _standardize(self, theta: Array) -> tuple[Array, Array]:
        """Map theta to standardised flow coordinates, with the log-determinant."""
        if self.bijector is None:
            unconstrained = theta
            bijector_log_det = jnp.zeros(theta.shape[:-1])
        else:
            unconstrained, bijector_log_det = self.bijector.inverse_and_log_det(theta)

        x = (unconstrained - self.loc) / self.scale
        scale_log_det = -jnp.sum(jnp.log(jnp.abs(self.scale)))
        return x, bijector_log_det + scale_log_det

    def _unstandardize(self, x: Array) -> tuple[Array, Array]:
        """Map standardised flow coordinates to theta, with the log-determinant."""
        unconstrained = self.loc + self.scale * x
        scale_log_det = jnp.sum(jnp.log(jnp.abs(self.scale)))
        if self.bijector is None:
            return unconstrained, scale_log_det + jnp.zeros(x.shape[:-1])
        theta, bijector_log_det = self.bijector.forward_and_log_det(unconstrained)
        return theta, scale_log_det + bijector_log_det

    def log_prob(self, theta: Array, pooled: Array) -> Array:
        """Score theta under the proposal at pooled features.

        Args:
            theta: Array
                Parameter values, shape ``(..., param_dim)``.
            pooled: Array
                Pooled encoder features, shape ``(..., in_dim)``.

        Returns:
            Array
                Proposal log-probabilities.
        """
        features = self._features(pooled)
        x, standardize_log_det = self._standardize(theta)
        batch_shape = jnp.broadcast_shapes(x.shape[:-1], features.shape[:-1])
        x = jnp.broadcast_to(x, batch_shape + (self.param_dim,))
        features = jnp.broadcast_to(features, batch_shape + (self.context_dim,))
        standardize_log_det = jnp.broadcast_to(standardize_log_det, batch_shape)
        z, inverse_log_det = self._inverse_and_log_det(x, features)
        return self._base().log_prob(z) + inverse_log_det + standardize_log_det

    def sample_and_log_prob(
        self,
        rng_key: Array,
        num_samples: int,
        pooled: Array,
    ) -> tuple[Array, Array]:
        """Sample from the proposal at pooled features and return log-probs.

        Args:
            rng_key: Array
                Random key.
            num_samples: int
                Number of samples.
            pooled: Array
                Pooled encoder features, shape ``(..., in_dim)``.

        Returns:
            tuple[Array, Array]
                Samples and their proposal log-probabilities.
        """
        features = self._features(pooled)
        z, base_log_prob = self._base().sample_and_log_prob(
            seed=rng_key,
            sample_shape=(num_samples,),
        )
        x, flow_log_det = self._forward_and_log_det(z, features)
        theta, output_log_det = self._unstandardize(x)
        return theta, base_log_prob - flow_log_det - output_log_det
