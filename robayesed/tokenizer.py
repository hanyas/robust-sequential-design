"""Tokenizers for converting raw inputs into weighted sets of tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import nnx
from jax import Array

if TYPE_CHECKING:
    from robayesed.envs.types import Normalizer


class PairTokenizer(nnx.Module):
    """Unit = one ``(design, observation)`` history pair."""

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

    @property
    def num_weights(self) -> int:
        return 1

    def __call__(self, observations: Array, designs: Array, mask: Array) -> tuple[Array, Array]:
        """Featurise each pair and read off its log-weight.

        Args:
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``. Each
                pair uses the post-step observation, so only ``[1:]`` is kept.
            designs: Array
                Chosen designs, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``.

        Returns:
            tuple[Array, Array]
                Tokens ``(..., T, raw_dim)`` and log-weights ``(..., T)``.
        """
        observations = observations[..., 1:, :]
        if self.normalizer is not None:
            observations = self.normalizer(observations)
        tokens = jnp.concatenate([designs, observations], axis=-1)
        return tokens, jnp.log(mask)[..., None]


class TransitionTokenizer(nnx.Module):
    """Unit = one ``(design, observation, next observation)`` transition triple."""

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

    @property
    def num_weights(self) -> int:
        return 1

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
        return tokens, jnp.log(mask)[..., None]


class BeliefTokenizer(nnx.Module):
    """Unit = one standardised particle of a weighted belief cloud."""

    def __init__(
        self,
        particle_dim: int,
        prior_mean: Array,
        prior_std: Array,
        *,
        use_nominal: bool = False,
    ):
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
            use_nominal: bool
                If ``True``, emit a second weight channel from the nominal
                (de-tilted) weights alongside the alpha-tilted ones, so a
                ``SetEncoder`` pools the same cloud under both the risk-tilted
                and the nominal posterior. Requires ``nominal_weights`` at
                call time.
        """
        self.particle_dim = int(particle_dim)
        self.use_nominal = bool(use_nominal)
        self.prior_mean = nnx.data(jnp.asarray(prior_mean))
        self.prior_std = nnx.data(jnp.asarray(prior_std))

    @property
    def raw_dim(self) -> int:
        return self.particle_dim

    @property
    def num_weights(self) -> int:
        return 2 if self.use_nominal else 1

    def __call__(
        self,
        particles: Array,
        weights: Array,
        nominal_weights: Array | None = None,
    ) -> tuple[Array, Array]:
        """Standardise the particles and stack their log-weights.

        Args:
            particles: Array
                Particles, shape ``(..., M, particle_dim)``.
            weights: Array
                Alpha-tilted per-particle weights summing to one over ``M``,
                shape ``(..., M)``.
            nominal_weights: Array | None
                Nominal (de-tilted) weights, same shape. Used as the second
                weight channel when ``use_nominal`` is set; ignored otherwise.

        Returns:
            tuple[Array, Array]
                Tokens ``(..., M, particle_dim)`` and log-weights
                ``(..., M, num_weights)`` — one channel (alpha) by default,
                two (alpha, nominal) when ``use_nominal`` is set.
        """
        tokens = (particles - self.prior_mean) / self.prior_std
        log_alpha = jnp.where(weights > 0.0, jnp.log(jnp.where(weights > 0.0, weights, 1.0)), -jnp.inf)
        if not self.use_nominal:
            return tokens, log_alpha[..., None]
        if nominal_weights is None:
            raise ValueError("nominal_weights is required when use_nominal=True")
        log_nominal = jnp.where(
            nominal_weights > 0.0,
            jnp.log(jnp.where(nominal_weights > 0.0, nominal_weights, 1.0)),
            -jnp.inf,
        )
        return tokens, jnp.stack([log_alpha, log_nominal], axis=-1)
