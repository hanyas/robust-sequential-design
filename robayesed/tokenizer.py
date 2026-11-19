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
                Per-dim affine layer applied to observations only; ``None`` disables rescaling.
        """
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)
        self.normalizer = normalizer

    @property
    def raw_dim(self) -> int:
        """Width of one token."""
        return self.obs_dim + self.design_dim

    @property
    def num_weights(self) -> int:
        """Number of log-weight columns per token (always one)."""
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
        """Width of one token."""
        return self.design_dim + 2 * self.obs_dim

    @property
    def num_weights(self) -> int:
        """Number of log-weight columns per token (always one)."""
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
