"""NNX belief-conditioned Gaussian policy."""

from __future__ import annotations

import jax.numpy as jnp
from distrax import Bijector
from flax import nnx
from jax import Array

from robayesed.arch import SetEncoder
from robayesed.policy.decoder import GaussDecoder
from robayesed.policy.head import GaussPolicyHead
from robayesed.policy.head import UniformPolicyHead
from robayesed.types import SMCBelief


class GaussSetPolicy(nnx.Module):
    """Belief- and observation-conditioned Gaussian policy."""

    def __init__(
        self,
        encoder: SetEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
    ):
        """Store the encoder and assemble the Gaussian head.

        Args:
            encoder: SetEncoder
                Set-transformer encoder over the particle cloud.
            decoder: GaussDecoder
                Maps the concatenation of the belief encoding and the current
                observation to (mean, log_std) of the base Gaussian. Its
                ``input_dim`` must equal ``encoder.out_dim + obs_dim``.
            bijector: Bijector
                Invertible map applied to the base Gaussian (e.g. Tanh
                squash) to produce the sampling distribution.
        """
        self.encoder = encoder
        self.head = GaussPolicyHead(decoder, bijector)

    @property
    def dim(self) -> int:
        return self.head.dim

    def reset(self, batch_size: int) -> None:
        """Return ``None`` to match the stateless belief-policy interface.

        Args:
            batch_size: int
                Number of parallel sequences (unused).

        Returns:
            None
                This policy does not maintain recurrent state.
        """
        return None

    def encode(
        self,
        belief: SMCBelief,
        observation: Array,
        *,
        nominal_weights: Array | None = None,
    ) -> Array:
        """Encode the belief and current observation into a decoder input.

        Args:
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).
            nominal_weights: Array | None
                Normalised nominal posterior weights, shape (..., M).
                Required when the tokenizer uses the nominal weight channel;
                otherwise ignored.

        Returns:
            Array
                Belief encoding concatenated with the observation, shape
                (..., encoder.out_dim + obs_dim).
        """
        belief_hidden = self.encoder(belief.particles, belief.weights, nominal_weights)
        return jnp.concatenate([belief_hidden, observation], axis=-1)

    def sample(
        self,
        rng_key: Array,
        belief: SMCBelief,
        observation: Array,
        *,
        nominal_weights: Array | None = None,
    ) -> tuple[None, Array, Array]:
        """Sample a design from the belief- and observation-conditioned policy.

        Args:
            rng_key: Array
                Random key for the sample.
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).
            nominal_weights: Array | None
                Normalised nominal posterior weights, shape (..., M).
                Required when the tokenizer uses the nominal weight channel;
                otherwise ignored.

        Returns:
            tuple[None, Array, Array]
                (None, sampled_design, deterministic_mean_design). The
                deterministic mean is the bijector applied to the Gaussian
                mean.
        """
        hidden = self.encode(belief, observation, nominal_weights=nominal_weights)
        design, mean = self.head.sample(rng_key, hidden)
        return None, design, mean

    def log_prob(
        self,
        design: Array,
        belief: SMCBelief,
        observation: Array,
        *,
        nominal_weights: Array | None = None,
    ) -> Array:
        """Score a design under the policy at a given belief and observation.

        Args:
            design: Array
                Design to score, shape (..., design_dim).
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).
            nominal_weights: Array | None
                Normalised nominal posterior weights, shape (..., M).
                Required when the tokenizer uses the nominal weight channel;
                otherwise ignored.

        Returns:
            Array
                Log-probability of ``design``, shape (...,).
        """
        hidden = self.encode(belief, observation, nominal_weights=nominal_weights)
        return self.head.log_prob(design, hidden)

    def sample_and_log_prob(
        self,
        rng_key: Array,
        belief: SMCBelief,
        observation: Array,
        *,
        nominal_weights: Array | None = None,
    ) -> tuple[None, Array, Array, Array]:
        """Sample a design and return its log-prob.

        Args:
            rng_key: Array
                Random key for the sample.
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).
            nominal_weights: Array | None
                Normalised nominal posterior weights, shape (..., M).
                Required when the tokenizer uses the nominal weight channel;
                otherwise ignored.

        Returns:
            tuple[None, Array, Array, Array]
                (None, sampled_design, log_prob, deterministic_mean_design).
        """
        hidden = self.encode(belief, observation, nominal_weights=nominal_weights)
        design, log_prob, mean = self.head.sample_and_log_prob(rng_key, hidden)
        return None, design, log_prob, mean

    def mean(
        self,
        belief: SMCBelief,
        observation: Array,
        *,
        nominal_weights: Array | None = None,
    ) -> Array:
        """Return the deterministic mean design for a given belief and observation.

        Args:
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).
            nominal_weights: Array | None
                Normalised nominal posterior weights, shape (..., M).
                Required when the tokenizer uses the nominal weight channel;
                otherwise ignored.

        Returns:
            Array
                ``bijector(mean)``, shape (..., design_dim).
        """
        hidden = self.encode(belief, observation, nominal_weights=nominal_weights)
        return self.head.mean(hidden)

    def entropy(self) -> Array:
        """Return the entropy of the base Gaussian at zero decoder input.

        Returns:
            Array
                Scalar base entropy.
        """
        return self.head.entropy()


class UniformSetPolicy(nnx.Module):
    """Paramless uniform sampler over ``[low, high]`` for warm-start collection."""

    def __init__(self, low: Array, high: Array):
        """Store the output range.

        Args:
            low: Array
                Lower bound, shape (design_dim,).
            high: Array
                Upper bound, shape (design_dim,).
        """
        self.head = UniformPolicyHead(low, high)

    @property
    def dim(self) -> int:
        return self.head.dim

    def reset(self, batch_size: int) -> None:
        """Return ``None`` to match the belief-policy interface.

        Args:
            batch_size: int
                Number of parallel sequences (unused).

        Returns:
            None
                This policy is stateless.
        """
        return None

    def sample(
        self,
        rng_key: Array,
        belief: SMCBelief,
        observation: Array,
        sample_shape: tuple[int, ...] = (),
    ) -> tuple[None, Array, Array]:
        """Draw an independent uniform design.

        Args:
            rng_key: Array
                Random key for the sample.
            belief: SMCBelief
                Ignored.
            observation: Array
                Ignored. Kept for interface compatibility.
            sample_shape: tuple[int, ...]
                Extra leading shape for batched sampling.

        Returns:
            tuple[None, Array, Array]
                (None, sampled_design, sampled_design).
        """
        design = self.head.sample(rng_key, sample_shape)
        return None, design, design
