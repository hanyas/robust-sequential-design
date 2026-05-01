"""
NNX belief-conditioned Gaussian policy.
"""

from __future__ import annotations

from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import Transformed
from flax import nnx
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.policy.arch import GaussDecoder
from rsed.policy.arch import MCBeliefEncoder
from rsed.types import PRNGKey
from rsed.types import SMCBelief


class BeliefGaussPolicy(nnx.Module):
    """Belief- and observation-conditioned Gaussian policy.

    The belief encodes the posterior over $\\theta$ up to $x_t$. The policy
    additionally conditions on $x_t$ because the BA-MDP transition depends
    on $x_t$ alongside $\\theta$, so the belief alone is not a sufficient
    statistic for the next design.
    """

    def __init__(
        self,
        encoder: MCBeliefEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
        alpha: float,
    ):
        """Store the encoder, Gaussian decoder, output bijector, and alpha.

        Args:
            encoder: MCBeliefEncoder
                Set-transformer encoder over the particle cloud.
            decoder: GaussDecoder
                Maps the concatenation of the belief encoding and the current
                observation to (mean, log_std) of the base Gaussian. Its
                ``in_dim`` must equal ``encoder.out_dim + obs_dim``.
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

    def _hidden(self, belief: SMCBelief, observation: Array) -> Array:
        _, nominal_weights = nominal_log_weights_from_alpha(belief, self.alpha)
        belief_hidden = self.encoder(belief.particles, belief.weights, nominal_weights)
        return jnp.concatenate([belief_hidden, observation], axis=-1)

    def pathwise_hidden(
        self,
        beliefs: SMCBelief,
        observations: Array,
    ) -> Array:
        raise NotImplementedError

    def _dist(self, hidden: Array) -> tuple[Transformed, Array]:
        mean, log_std = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        return Transformed(distribution=base, bijector=self.bijector), mean

    def sample(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[None, Array, Array]:
        """Sample a design from the belief- and observation-conditioned policy.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).

        Returns:
            tuple[None, Array, Array]
                (None, sampled_design, deterministic_mean_design). The
                deterministic mean is the bijector applied to the Gaussian
                mean.
        """
        hidden = self._hidden(belief, observation)
        dist, mean = self._dist(hidden)
        design = dist.sample(seed=rng_key)
        return None, design, self.bijector.forward(mean)

    def log_prob(
        self,
        design: Array,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        """Score a design under the policy at a given belief and observation.

        Args:
            design: Array
                Design to score, shape (..., design_dim).
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).

        Returns:
            Array
                Log-probability of ``design``, shape (...,).
        """
        hidden = self._hidden(belief, observation)
        dist, _ = self._dist(hidden)
        return dist.log_prob(design)

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[None, Array, Array, Array]:
        """Sample a design and return its log-prob.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).

        Returns:
            tuple[None, Array, Array, Array]
                (None, sampled_design, log_prob, deterministic_mean_design).
        """
        hidden = self._hidden(belief, observation)
        dist, mean = self._dist(hidden)
        design, log_prob = dist.sample_and_log_prob(seed=rng_key)
        return None, design, log_prob, self.bijector.forward(mean)

    def mean(
        self,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        """Return the deterministic mean design for a given belief and observation.

        Args:
            belief: SMCBelief
                Current particle approximation of the posterior.
            observation: Array
                Current observation $x_t$, shape (..., obs_dim).

        Returns:
            Array
                ``bijector(mean)``, shape (..., design_dim).
        """
        hidden = self._hidden(belief, observation)
        m, _ = self.decoder(hidden)
        return self.bijector.forward(m)

    def entropy(self) -> Array:
        """Return the entropy of the base Gaussian at zero decoder input.

        Routing through ``decoder(zeros)`` rather than reading a fixed
        ``log_std`` Param keeps the method correct for both
        ``GaussDecoder`` (state-independent log-std) and
        ``MultiHeadGaussDecoder`` (state-dependent log-std). For the
        former this is the constant base entropy; for the latter it
        reports the log-std at zero hidden — i.e. the bias of the
        log-std head, which is also the value at initialisation.

        The decoder's input is the concatenation of the belief encoding
        and the current observation, so the zero hidden has shape
        ``(decoder.input_dim,) == (encoder.output_dim + obs_dim,)``.

        Returns:
            Array
                Scalar base entropy.
        """
        zero_hidden = jnp.zeros((self.decoder.input_dim,))
        _, log_std = self.decoder(zero_hidden)
        base = MultivariateNormalDiag(loc=jnp.zeros_like(log_std), scale_diag=jnp.exp(log_std))
        return base.entropy()


class BeliefUniformPolicy(nnx.Module):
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
        observation: Array,
        sample_shape: tuple[int, ...] = (),
    ) -> tuple[None, Array, Array]:
        """Draw an independent uniform design.

        Args:
            rng_key: PRNGKey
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
        design = random.uniform(
            key=rng_key,
            shape=(*sample_shape, self._dim),
            minval=self.low,
            maxval=self.high,
        )
        return None, design, design


@nnx.jit
def train_belief_gauss_policy(
    policy: BeliefGaussPolicy,
    optimizer: nnx.Optimizer,
    designs: Array,
    beliefs: SMCBelief,
    observations: Array,
    sign: float = 1.0,
) -> tuple[Array, Array]:
    """Maximise the log-probability of sampled designs via a single Adam step.

    The policy and optimizer state are mutated in place.

    Args:
        policy: BeliefGaussPolicy
            Policy whose parameters will be updated.
        optimizer: nnx.Optimizer
            Optimiser wrapping ``policy``.
        designs: Array
            Flat batch of designs, shape (B, design_dim).
        beliefs: SMCBelief
            Flat batch of belief states (leading axis ``(B, ...)``).
        observations: Array
            Flat batch of observations $x_t$, shape (B, obs_dim).

    Returns:
        tuple[Array, Array]
            Scalar M-step loss and the global L2 gradient norm before the
            optimizer update (``optax.global_norm``).
    """

    def loss_fn(p: BeliefGaussPolicy) -> Array:
        log_probs = p.log_prob(designs, beliefs, observations)
        return -1.0 * sign * jnp.mean(log_probs)

    loss, grads = nnx.value_and_grad(loss_fn)(policy)
    grad_norm = optax.global_norm(grads)
    optimizer.update(policy, grads)
    return loss, grad_norm
