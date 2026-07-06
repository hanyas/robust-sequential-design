"""History-conditioned Gaussian proposals."""

from __future__ import annotations

from typing import Sequence

from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import MultivariateNormalTri
from distrax import Transformed
from flax import nnx
from jax import Array
import jax.numpy as jnp

from rsed.arch import PooledTransitionEncoder


class HistoryGaussProposal(nnx.Module):
    """History-conditioned Gaussian proposal over theta."""

    def __init__(
        self,
        encoder: PooledTransitionEncoder,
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
        """Create a Gaussian head on top of a transition-history encoder.

        Args:
            encoder: PooledTransitionEncoder
                Transition-history encoder.
            hidden_dim: Sequence[int]
                Hidden layer widths after the encoder.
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
        d = encoder.dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.encoder = encoder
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
        return self.param_dim

    def dist(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ):
        """Return the proposal distribution for one masked history.

        Args:
            observations: Array
                Observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Valid-transition mask, shape ``(..., T)``.

        Returns:
            distrax.Distribution
                Proposal distribution over theta.
        """
        features = self.encoder(observations, designs, mask)
        return self._dist_from_features(features)

    def _dist_from_features(self, x: Array):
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
        dist = self._dist_from_features(self.encoder.prefix_pool(observations, designs))
        return dist.log_prob(theta)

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
        return self.dist(observations, designs, mask).log_prob(theta)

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
        dist = self.dist(observations, designs, mask)
        return dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_samples,))
