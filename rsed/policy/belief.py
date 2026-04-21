"""
NNX belief-conditioned Gaussian policy.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from distrax import Bijector, MultivariateNormalDiag, Transformed
from flax import nnx
from jax import Array, random

from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.policy.arch import BeliefEncoder, GaussDecoder
from rsed.types import PRNGKey, SMCBelief


class BeliefGaussPolicy(nnx.Module):
    """Belief-conditioned Gaussian policy: encoder(belief) -> decoder.

    The belief is assumed to already absorb the most recent observation,
    so the policy conditions on the belief alone.
    """

    def __init__(
        self,
        encoder: BeliefEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
        alpha: float,
    ):
        """Store the encoder, Gaussian decoder, output bijector, and alpha.

        Args:
            encoder: BeliefEncoder
                Set-transformer encoder over the particle cloud.
            decoder: GaussDecoder
                Maps the belief hidden state to (mean, log_std) of the base
                Gaussian. Its ``in_dim`` must match ``encoder``'s hidden
                output dimension.
            bijector: Bijector
                Invertible map applied to the base Gaussian (e.g. Tanh
                squash) to produce the sampling distribution.
            alpha: float
                Robustness parameter in (0, 1]. Used to recover nominal
                weights from the alpha-tilted log weights.
        """
        self.encoder = encoder
        self.decoder = decoder
        self.bijector = nnx.data(bijector)
        self.alpha = float(alpha)

    @property
    def dim(self) -> int:
        return self.decoder.dim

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

    def _hidden(self, belief: SMCBelief) -> Array:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, self.alpha)
        return self.encoder(belief.particles, belief.weights, nominal_weights)

    def _dist(self, hidden: Array) -> tuple[Transformed, Array]:
        mean, log_std = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        return Transformed(distribution=base, bijector=self.bijector), mean

    def sample(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
    ) -> tuple[None, Array, Array]:
        """Sample a design from the belief-conditioned policy.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            belief: SMCBelief
                Current particle approximation of the posterior.

        Returns:
            tuple[None, Array, Array]
                (None, sampled_design, deterministic_mean_design). The
                deterministic mean is the bijector applied to the Gaussian
                mean.
        """
        hidden = self._hidden(belief)
        dist, mean = self._dist(hidden)
        design = dist.sample(seed=rng_key)
        return None, design, self.bijector.forward(mean)

    def log_prob(
        self,
        design: Array,
        belief: SMCBelief,
    ) -> Array:
        """Score a design under the policy at a given belief.

        Args:
            design: Array
                Design to score, shape (..., design_dim).
            belief: SMCBelief
                Current particle approximation of the posterior.

        Returns:
            Array
                Log-probability of ``design``, shape (...,).
        """
        hidden = self._hidden(belief)
        dist, _ = self._dist(hidden)
        return dist.log_prob(design)

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
    ) -> tuple[None, Array, Array, Array]:
        """Sample a design and return its log-prob.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            belief: SMCBelief
                Current particle approximation of the posterior.

        Returns:
            tuple[None, Array, Array, Array]
                (None, sampled_design, log_prob, deterministic_mean_design).
        """
        hidden = self._hidden(belief)
        dist, mean = self._dist(hidden)
        design, log_prob = dist.sample_and_log_prob(seed=rng_key)
        return None, design, log_prob, self.bijector.forward(mean)

    def mean(
        self,
        belief: SMCBelief,
    ) -> Array:
        """Return the deterministic mean design for a given belief.

        Args:
            belief: SMCBelief
                Current particle approximation of the posterior.

        Returns:
            Array
                ``bijector(mean)``, shape (..., design_dim).
        """
        hidden = self._hidden(belief)
        m, _ = self.decoder(hidden)
        return self.bijector.forward(m)


class UniformBeliefPolicy(nnx.Module):
    """Paramless uniform sampler over ``[low, high]`` for warm-start collection.

    Exposes the same ``reset`` / ``sample`` signatures as
    ``BeliefGaussPolicy`` so the collector can consume either. Holds no
    Variables.
    """

    def __init__(self, low: Array, high: Array):
        """Store the output range.

        Args:
            low: Array
                Lower bound, shape (design_dim,).
            high: Array
                Upper bound, shape (design_dim,).
        """
        self.low = nnx.data(jnp.asarray(low))
        self.high = nnx.data(jnp.asarray(high))
        self._dim = int(self.low.shape[-1])

    @property
    def dim(self) -> int:
        return self._dim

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
        rng_key: PRNGKey,
        belief: SMCBelief,
        sample_shape: tuple[int, ...] = (),
    ) -> tuple[None, Array, Array]:
        """Draw an independent uniform design.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            belief: SMCBelief
                Ignored.
            sample_shape: tuple[int, ...]
                Extra leading shape for batched sampling.

        Returns:
            tuple[None, Array, Array]
                (None, sampled_design, sampled_design).
        """
        design = random.uniform(
            key=rng_key,
            shape=(*sample_shape, self._dim),
            minval=self.low,
            maxval=self.high,
        )
        return None, design, design


@nnx.jit
def train_gauss_belief_policy(
    policy: BeliefGaussPolicy,
    optimizer: nnx.Optimizer,
    designs: Array,
    beliefs: SMCBelief,
) -> Array:
    """Maximise the log-probability of sampled designs via a single Adam step.

    The policy and optimizer state are mutated in place.

    Args:
        policy: BeliefGaussPolicy
            Policy whose parameters will be updated.
        optimizer: nnx.Optimizer
            Optimiser wrapping ``policy``.
        designs: Array
            Designs drawn per belief, shape (T, N, design_dim).
        beliefs: SMCBelief
            Per-step belief states (leading axes ``(T, N, ...)``).

    Returns:
        Array
            Scalar M-step loss (negative mean summed log-prob).
    """

    def loss_fn(p: BeliefGaussPolicy) -> Array:
        log_probs = jax.vmap(
            lambda d, b: p.log_prob(d, b),
            in_axes=(0, 0),
        )(designs, beliefs)
        return -jnp.mean(jnp.sum(log_probs, axis=0))

    loss, grads = nnx.value_and_grad(loss_fn)(policy)
    optimizer.update(policy, grads)
    return loss
