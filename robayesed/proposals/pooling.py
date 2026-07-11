"""History-conditioned proposal: transition-history encoder -> proposal head."""

from __future__ import annotations

from flax import nnx
from jax import Array

from robayesed.arch import PoolingEncoder
from robayesed.proposals import FlowProposalHead
from robayesed.proposals import GaussProposalHead

ProposalHead = GaussProposalHead | FlowProposalHead


class PoolingProposal(nnx.Module):
    """History-conditioned proposal over theta: pooling encoder -> density head."""

    def __init__(self, encoder: PoolingEncoder, head: ProposalHead):
        """Store the transition-history encoder and the proposal density head.

        Args:
            encoder: PoolingEncoder
                Transition-history encoder producing pooled features.
            head: ProposalHead
                Density head mapping pooled features to a theta distribution
                (``GaussProposalHead`` or ``FlowProposalHead``). Its ``in_dim``
                must equal ``encoder.dim``.
        """
        self.encoder = encoder
        self.head = head

    @property
    def dim(self) -> int:
        return self.head.dim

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
        return self.head.log_prob(theta, self.encoder(observations, designs, mask))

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
        return self.head.sample_and_log_prob(rng_key, num_samples, self.encoder(observations, designs, mask))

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
        return self.head.log_prob(theta, self.encoder.prefix(observations, designs))
