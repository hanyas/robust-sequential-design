"""NNX recurrent Gaussian policy."""

from __future__ import annotations

from distrax import Bijector
from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp
import optax

from robayesed.arch import RecurrentEncoder
from robayesed.policy.decoder import GaussDecoder
from robayesed.policy.head import GaussPolicyHead
from robayesed.policy.head import UniformPolicyHead


class GaussRecurrentPolicy(nnx.Module):
    """Recurrent Gaussian policy: encoder -> Gaussian head."""

    def __init__(
        self,
        encoder: RecurrentEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
    ):
        """Store the encoder and assemble the Gaussian head.

        Args:
            encoder: RecurrentEncoder
                Recurrent encoder over (observation, design) pairs.
            decoder: GaussDecoder
                Maps hidden state to (mean, log_std) of the base Gaussian.
            bijector: Bijector
                Invertible map applied to the base Gaussian (e.g. Tanh
                squash) to produce the sampling distribution.
        """
        self.encoder = encoder
        self.head = GaussPolicyHead(decoder, bijector)

    @property
    def dim(self) -> int:
        return self.head.dim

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

    def encode_pathwise(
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

    def sample(
        self,
        rng_key: Array,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array, Array]:
        """Advance the encoder and sample a new design.

        Args:
            rng_key: Array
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
        design_sample, mean_design = self.head.sample(rng_key, hidden)
        return next_carry, design_sample, mean_design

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
        return self.head.log_prob(next_design, hidden)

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
        return next_carry, self.head.log_prob(next_design, hidden)

    def sample_and_log_prob(
        self,
        rng_key: Array,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array, Array, Array]:
        """Advance the encoder, sample a design, and return its log-prob.

        Args:
            rng_key: Array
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
        next_design, log_prob, mean_design = self.head.sample_and_log_prob(rng_key, hidden)
        return next_carry, next_design, log_prob, mean_design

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
        return next_carry, self.head.mean(hidden)

    def entropy(self) -> Array:
        """Return the entropy of the base Gaussian at zero encoder output.

        Returns:
            Array
                Scalar base entropy.
        """
        return self.head.entropy()

    def pathwise_log_prob(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Sum log-probs of ``designs[1:]`` under the policy along a trajectory.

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


class UniformRecurrentPolicy(nnx.Module):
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
        rng_key: Array,
        carry,
        observation: Array,
        design: Array,
    ) -> tuple[None, Array, Array]:
        """Draw an independent uniform design.

        Args:
            rng_key: Array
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
                ``GaussRecurrentPolicy.sample``.
        """
        next_design = self.head.sample(rng_key, observation.shape[:-1])
        return None, next_design, next_design


@nnx.jit
def train_gauss_recurrent_policy(
    policy: GaussRecurrentPolicy,
    optimizer: nnx.Optimizer,
    observations: Array,
    designs: Array,
    sign: float = 1.0,
) -> tuple[Array, Array]:
    """Take a single Adam step on the pathwise log-probability.

    Args:
        policy: GaussRecurrentPolicy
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

    def loss_fn(p: GaussRecurrentPolicy) -> Array:
        log_probs = p.pathwise_log_prob(observations, designs)
        return -1.0 * sign * jnp.mean(log_probs)

    loss, grads = nnx.value_and_grad(loss_fn)(policy)
    grad_norm = optax.global_norm(grads)
    optimizer.update(policy, grads)
    return loss, grad_norm
