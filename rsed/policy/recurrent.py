"""
NNX recurrent Gaussian policy.
"""

from __future__ import annotations

from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import Transformed
from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.policy.arch import GaussDecoder
from rsed.policy.arch import GruHistoryEncoder
from rsed.types import PRNGKey


class RecurrentHistoryGaussPolicy(nnx.Module):
    """Recurrent Gaussian policy: encoder -> (mean, log_std) -> bijector."""

    def __init__(
        self,
        encoder: GruHistoryEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
    ):
        """Store the encoder, Gaussian decoder, and output bijector.

        Args:
            encoder: GruHistoryEncoder
                Recurrent encoder over (observation, design) pairs.
            decoder: GaussDecoder
                Maps hidden state to (mean, log_std) of the base Gaussian.
            bijector: Bijector
                Invertible map applied to the base Gaussian (e.g. Tanh
                squash) to produce the sampling distribution.
        """
        self.encoder = encoder
        self.decoder = decoder
        self.bijector = nnx.data(bijector)

    @property
    def dim(self) -> int:
        return self.decoder.dim

    def reset(self, batch_size: int) -> list[Array]:
        """Return a zero-initialised encoder carry.

        Args:
            batch_size: int
                Number of parallel sequences.

        Returns:
            list[Array]
                Zero-initialised GRU carry states.
        """
        return self.encoder.reset(batch_size)

    def encode(
        self,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array]:
        """Advance the encoder by one step.

        Args:
            carry: list[Array]
                Per-cell GRU carry.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array]
                (next_carry, hidden_output).
        """
        return self.encoder(carry, observation, design)

    def pathwise_hidden(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        """Scan the encoder over a full trajectory.

        Args:
            observations: Array
                Observations, shape (T+1, N, obs_dim).
            designs: Array
                Previous designs, shape (T+1, N, design_dim).

        Returns:
            Array
                Per-step hidden outputs, shape (T+1, N, hidden_dim), where
                entry t summarises the history after consuming
                (observations[t], designs[t]).
        """
        return self.encoder.pathwise(observations, designs)

    def _dist(self, hidden: Array) -> tuple[Transformed, Array]:
        mean, log_std = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        return Transformed(distribution=base, bijector=self.bijector), mean

    def sample(
        self,
        rng_key: PRNGKey,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array, Array]:
        """Advance the encoder and sample a new design.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            carry: list[Array]
                Per-cell GRU carry.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array, Array]
                (next_carry, sampled_design, deterministic_mean_design). The
                deterministic mean is the bijector applied to the Gaussian
                mean.
        """
        next_carry, hidden = self.encoder(carry, observation, design)
        dist, mean = self._dist(hidden)
        next_design = dist.sample(seed=rng_key)
        return next_carry, next_design, self.bijector.forward(mean)

    def log_prob(
        self,
        next_design: Array,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> Array:
        """Score a design under the policy at a given history step.

        Args:
            next_design: Array
                Design to score, shape (..., design_dim).
            carry: list[Array]
                Per-cell GRU carry entering the step.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            Array
                Log-probability of ``next_design``, shape (...,).
        """
        _, hidden = self.encoder(carry, observation, design)
        dist, _ = self._dist(hidden)
        return dist.log_prob(next_design)

    def carry_and_log_prob(
        self,
        next_design: Array,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array]:
        """Advance the encoder and score a design in one shot.

        Args:
            next_design: Array
                Design to score, shape (..., design_dim).
            carry: list[Array]
                Per-cell GRU carry entering the step.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array]
                (next_carry, log_prob).
        """
        next_carry, hidden = self.encoder(carry, observation, design)
        dist, _ = self._dist(hidden)
        return next_carry, dist.log_prob(next_design)

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array, Array, Array]:
        """Advance the encoder, sample a design, and return its log-prob.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            carry: list[Array]
                Per-cell GRU carry.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array, Array, Array]
                (next_carry, sampled_design, log_prob, deterministic_mean_design).
        """
        next_carry, hidden = self.encoder(carry, observation, design)
        dist, mean = self._dist(hidden)
        next_design, log_prob = dist.sample_and_log_prob(seed=rng_key)
        return next_carry, next_design, log_prob, self.bijector.forward(mean)

    def mean(
        self,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array]:
        """Advance the encoder and return the deterministic mean design.

        Args:
            carry: list[Array]
                Per-cell GRU carry.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array]
                (next_carry, bijector(mean)).
        """
        next_carry, hidden = self.encoder(carry, observation, design)
        m, _ = self.decoder(hidden)
        return next_carry, self.bijector.forward(m)

    def entropy(self) -> Array:
        """Return the entropy of the base Gaussian at zero encoder output.

        Routing through ``decoder(zeros)`` rather than reading a fixed
        ``log_std`` Param keeps the method correct for both
        ``GaussDecoder`` (state-independent log-std) and
        ``MultiHeadGaussDecoder`` (state-dependent log-std). For the
        former this is identical to the previous behaviour; for the
        latter it reports the log-std at zero hidden — i.e. the bias of
        the log-std head, which is also the value at initialisation.

        Returns:
            Array
                Scalar base entropy.
        """
        zero_hidden = jnp.zeros((self.encoder.dim,))
        _, log_std = self.decoder(zero_hidden)
        base = MultivariateNormalDiag(loc=jnp.zeros_like(log_std), scale_diag=jnp.exp(log_std))
        return base.entropy()

    def pathwise_log_prob(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Sum log-probs of ``designs[1:]`` under the policy along a trajectory.

        At each step the encoder consumes ``(observations[t], designs[t])``
        and the decoder scores ``designs[t+1]``. The scan is checkpointed so
        that encoder activations are rematerialised in the backward pass.

        Args:
            observations: Array
                Observations, shape (T+1, N, obs_dim). Only the first T
                entries are fed to the encoder.
            designs: Array
                Designs, shape (T+1, N, design_dim). ``designs[0]`` is the
                (typically zero) initial placeholder; ``designs[1:]`` are the
                designs to be scored.

        Returns:
            Array
                Per-sequence summed log-probabilities, shape (N,).
        """
        batch_size = designs.shape[1]
        init_carry = self.encoder.reset(batch_size)

        @jax.checkpoint
        def step(carry, args):
            next_design, obs, prev_design = args
            next_carry, log_prob = self.carry_and_log_prob(
                next_design=next_design,
                carry=carry,
                observation=obs,
                design=prev_design,
            )
            return next_carry, log_prob

        _, log_probs = jax.lax.scan(
            f=step,
            init=init_carry,
            xs=(designs[1:], observations[:-1], designs[:-1]),
        )
        return jnp.sum(log_probs, axis=0)


class RecurrentHistoryUniformPolicy(nnx.Module):
    """Paramless uniform sampler over ``[low, high]`` for warm-start collection.

    Exposes the same ``reset`` / ``sample`` signatures as
    ``RecurrentHistoryGaussPolicy`` so the collector can consume either. Holds no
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
        """Return ``None`` to match the recurrent-policy interface.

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
        carry,
        observation: Array,
        design: Array,
    ) -> tuple[None, Array, Array]:
        """Draw an independent uniform design.

        Args:
            rng_key: PRNGKey
                Random key for the sample.
            carry:
                Ignored. Kept for interface compatibility.
            observation: Array
                Observation at the current step, shape (..., obs_dim). Only
                its leading shape is used to size the batch.
            design: Array
                Previous design. Ignored.

        Returns:
            tuple[None, Array, Array]
                (None, sampled_design, sampled_design). The last entry
                mirrors the "deterministic design" slot of
                ``RecurrentHistoryGaussPolicy.sample``.
        """
        batch_shape = observation.shape[:-1]
        shape = (*batch_shape, self._dim)
        next_design = random.uniform(
            key=rng_key,
            shape=shape,
            minval=self.low,
            maxval=self.high,
        )
        return None, next_design, next_design


@nnx.jit
def train_recurrent_history_gauss_policy(
    policy: RecurrentHistoryGaussPolicy,
    optimizer: nnx.Optimizer,
    observations: Array,
    designs: Array,
    sign: float = 1.0,
) -> tuple[Array, Array]:
    """Take a single Adam step on the pathwise log-probability.

    The policy and optimizer state are mutated in place.

    Args:
        policy: RecurrentHistoryGaussPolicy
            Policy whose parameters will be updated.
        optimizer: nnx.Optimizer
            Optimiser wrapping ``policy``.
        observations: Array
            Trajectory observations, shape (T+1, N, obs_dim).
        designs: Array
            Trajectory designs, shape (T+1, N, design_dim).
        sign: float
            Multiplier on the loss. Defaults to ``+1`` (gradient descent on
            ``+log_probs``); pass ``-1`` to flip the gradient direction
            (e.g. when the risk parameter $\\eta_\\alpha$ is negative).

    Returns:
        tuple[Array, Array]
            Scalar M-step loss and the global L2 gradient norm before the
            optimizer update.
    """

    def loss_fn(p: RecurrentHistoryGaussPolicy) -> Array:
        log_probs = p.pathwise_log_prob(observations, designs)
        return -1.0 * sign * jnp.mean(log_probs)

    loss, grads = nnx.value_and_grad(loss_fn)(policy)
    grad_norm = optax.global_norm(grads)
    optimizer.update(policy, grads)
    return loss, grad_norm
