"""
NNX belief- and observation-conditioned Q-critic ensemble.
"""

from __future__ import annotations

from typing import Callable

from flax import nnx
from jax import Array
import jax.numpy as jnp

from rsed.critic.recurrent import QHead
from rsed.critic.recurrent import _ens_evaluate
from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.policy.arch import MCBeliefEncoder
from rsed.types import SMCBelief


class BeliefCriticEnsemble(nnx.Module):
    """Shared ``MCBeliefEncoder`` with an ensemble-axis ``QHead``.

    At each step the encoder summarises the particle cloud, and the
    summary is concatenated with the current observation to form the
    hidden state. ``alpha`` mirrors ``BeliefGaussPolicy.alpha`` so the
    encoder sees the same risk-tilted weights as the policy.
    """

    def __init__(
        self,
        encoder: MCBeliefEncoder,
        heads: QHead,
        num_heads: int,
        alpha: float,
    ):
        """Store the shared encoder, the ensemble-axis head, and the risk parameter.

        Args:
            encoder: MCBeliefEncoder
                Set-transformer encoder over the particle cloud, shared by
                every head.
            heads: QHead
                Ensemble-axis head whose Params have a leading axis of
                size ``num_heads``.
            num_heads: int
                Number of critics in the ensemble.
            alpha: float
                Robustness parameter in (0, 1]. Used to recover nominal
                weights from the alpha-tilted log weights.
        """
        self.encoder = encoder
        self.heads = heads
        self.num_heads = int(num_heads)
        self.alpha = float(alpha)

    def _hidden(self, belief: SMCBelief, observation: Array) -> Array:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, self.alpha)
        belief_hidden = self.encoder(belief.particles, belief.weights, nominal_weights)
        return jnp.concatenate([belief_hidden, observation], axis=-1)

    def pathwise_hidden(
        self,
        beliefs: SMCBelief,
        observations: Array,
    ) -> Array:
        """Per-step belief+observation encodings along a trajectory.

        Args:
            beliefs: SMCBelief
                Per-step belief clouds. Each leaf has leading shape
                ``(T+1, N, ...)``.
            observations: Array
                Per-step observations, shape ``(T+1, N, obs_dim)``.

        Returns:
            Array
                Per-step concatenated belief and observation encodings,
                shape ``(T+1, N, encoder.dim + obs_dim)``.
        """
        T_plus, N = observations.shape[0], observations.shape[1]
        _, nominal_weights = nominal_log_weights_from_alpha(beliefs, self.alpha)

        flat_particles = beliefs.particles.reshape(T_plus * N, *beliefs.particles.shape[2:])
        flat_alpha = beliefs.weights.reshape(T_plus * N, *beliefs.weights.shape[2:])
        flat_nominal = nominal_weights.reshape(T_plus * N, *nominal_weights.shape[2:])

        flat_belief_hidden = self.encoder(flat_particles, flat_alpha, flat_nominal)
        belief_hidden = flat_belief_hidden.reshape(T_plus, N, -1)
        return jnp.concatenate([belief_hidden, observations], axis=-1)

    def evaluate_ensemble(self, hidden: Array, design: Array) -> Array:
        """Evaluate every head at the same (hidden, design).

        Args:
            hidden: Array
                Hidden state, shape (..., hidden_dim).
            design: Array
                Design, shape (..., design_dim).

        Returns:
            Array
                Per-head Q-values, shape (num_heads, ...).
        """
        return _ens_evaluate(self.heads, hidden, design)

    def evaluate_ensemble_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array:
        """Evaluate every head at each design in a leading batch axis.

        Args:
            hidden: Array
                Shared hidden states, shape (T, N, hidden_dim).
            designs: Array
                Designs with a leading batch axis B, shape
                (M, T, N, design_dim).

        Returns:
            Array
                Per-head Q-values, shape (num_heads, M, T, N).
        """
        batch_size = designs.shape[0]
        hidden_b = jnp.broadcast_to(hidden[None, ...], (batch_size,) + hidden.shape)
        return _ens_evaluate(self.heads, hidden_b, designs)


def create_belief_critic_ensemble(
    encoder_factory: Callable[[nnx.Rngs], MCBeliefEncoder],
    head_factory: Callable[[nnx.Rngs], QHead],
    num_heads: int,
    alpha: float,
    *,
    rngs: nnx.Rngs,
) -> BeliefCriticEnsemble:
    """Build a shared-encoder belief-critic ensemble.

    Args:
        encoder_factory: Callable[[nnx.Rngs], MCBeliefEncoder]
            Builds the shared belief encoder.
        head_factory: Callable[[nnx.Rngs], QHead]
            Builds one Q-head. Called under ``nnx.vmap`` so the resulting
            Params gain a leading ensemble axis.
        num_heads: int
            Number of critics in the ensemble.
        alpha: float
            Robustness parameter in (0, 1].
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        BeliefCriticEnsemble
            Shared-encoder ensemble with an ensemble-axis head.
    """
    encoder = encoder_factory(rngs)

    @nnx.split_rngs(splits=num_heads)
    @nnx.vmap(in_axes=0, out_axes=0, axis_size=num_heads)
    def _make_heads(rngs: nnx.Rngs) -> QHead:
        return head_factory(rngs)

    heads = _make_heads(rngs)
    return BeliefCriticEnsemble(
        encoder=encoder,
        heads=heads,
        num_heads=num_heads,
        alpha=alpha,
    )
