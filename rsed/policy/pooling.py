"""NNX permutation-invariant deep-set Gaussian policy over (design, observation) history pairs."""

from __future__ import annotations

from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import Transformed
from flax import nnx
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.arch import PoolingEncoder
from rsed.policy.decoder import GaussDecoder


class GaussPoolingPolicy(nnx.Module):
    """Permutation-invariant deep-set policy: history encoder -> Gaussian + bijector."""

    def __init__(
        self,
        encoder: PoolingEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
    ):
        """Store the encoder, Gaussian decoder, and output bijector.

        Args:
            encoder: PoolingEncoder
                Permutation-invariant deep-set encoder over history pairs.
            decoder: GaussDecoder
                Maps the pooled history encoding (concatenated with the current
                observation and last design) to (mean, log_std) of the base
                Gaussian. Its ``input_dim`` must be
                ``pooling_dim + obs_dim + design_dim``.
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

    def reset(self, batch_size: int) -> None:
        """Return ``None`` to match the recurrent-policy carry interface.

        Args:
            batch_size: int
                Number of parallel sequences (unused).

        Returns:
            None
        """
        return None

    def encode(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Encode the cached history into a fixed-size decoder input.

        Args:
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``. Bool or float.

        Returns:
            Array
                Pooled history encoding concatenated with the current
                observation and last design, shape
                ``(..., pooling_dim + obs_dim + design_dim)``.
        """
        pair_obs = observations[..., 1:, :]
        pooled = self.encoder(pair_obs, designs, mask.astype(designs.dtype))

        k = mask.sum(-1).astype(jnp.int32)
        k = jnp.broadcast_to(k, observations.shape[:-2])

        current_obs = jnp.take_along_axis(observations, k[..., None, None], axis=-2)[..., 0, :]

        prev = jnp.maximum(k - 1, 0)
        last_design = jnp.take_along_axis(designs, prev[..., None, None], axis=-2)[..., 0, :]
        last_design = jnp.where((k > 0)[..., None], last_design, 0.0)

        return jnp.concatenate([pooled, current_obs, last_design], axis=-1)

    def _dist(self, hidden: Array) -> tuple[Transformed, Array]:
        mean, log_std = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        return Transformed(distribution=base, bijector=self.bijector), mean

    def sample(
        self,
        rng_key: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array]:
        """Encode the cached history and sample a new design.

        Args:
            rng_key: Array
                Random key for the sample.
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``.

        Returns:
            tuple[None, Array, Array]
                ``(None, sampled_design, deterministic_mean_design)``. The
                first slot mirrors the recurrent-policy carry interface.
        """
        hidden = self.encode(observations, designs, mask)
        dist, mean = self._dist(hidden)
        next_design = dist.sample(seed=rng_key)
        return None, next_design, self.bijector.forward(mean)

    def log_prob(
        self,
        next_design: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Score a design under the policy at a given history step.

        Args:
            next_design: Array
                Design to score, shape ``(..., design_dim)``.
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``.

        Returns:
            Array
                Log-probability of ``next_design``, shape ``(...,)``.
        """
        hidden = self.encode(observations, designs, mask)
        dist, _ = self._dist(hidden)
        return dist.log_prob(next_design)

    def sample_and_log_prob(
        self,
        rng_key: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array, Array]:
        """Encode the cached history, sample a design, and return its log-prob.

        Args:
            rng_key: Array
                Random key for the sample.
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``.

        Returns:
            tuple[None, Array, Array, Array]
                ``(None, sampled_design, log_prob, deterministic_mean_design)``.
        """
        hidden = self.encode(observations, designs, mask)
        dist, mean = self._dist(hidden)
        next_design, log_prob = dist.sample_and_log_prob(seed=rng_key)
        return None, next_design, log_prob, self.bijector.forward(mean)

    def mean(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array]:
        """Encode the cached history and return the deterministic mean design.

        Args:
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``.

        Returns:
            tuple[None, Array]
                ``(None, bijector(mean))``.
        """
        hidden = self.encode(observations, designs, mask)
        m, _ = self.decoder(hidden)
        return None, self.bijector.forward(m)

    def entropy(self) -> Array:
        """Return the entropy of the base Gaussian at zero decoder input.

        Returns:
            Array
                Scalar base entropy.
        """
        zero_hidden = jnp.zeros((self.decoder.input_dim,))
        _, log_std = self.decoder(zero_hidden)
        base = MultivariateNormalDiag(loc=jnp.zeros_like(log_std), scale_diag=jnp.exp(log_std))
        return base.entropy()


class UniformPoolingPolicy(nnx.Module):
    """Paramless uniform sampler over ``[low, high]`` for warm-start collection."""

    def __init__(self, low: Array, high: Array):
        """Store the output range.

        Args:
            low: Array
                Lower bound, shape ``(design_dim,)``.
            high: Array
                Upper bound, shape ``(design_dim,)``.
        """
        self.low = nnx.data(jnp.asarray(low))
        self.high = nnx.data(jnp.asarray(high))
        self._dim = int(self.low.shape[-1])

    @property
    def dim(self) -> int:
        return self._dim

    def reset(self, batch_size: int) -> None:
        """Return ``None`` to match the pooled-policy interface.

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
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array]:
        """Draw an independent uniform design.

        Args:
            rng_key: Array
                Random key for the sample.
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
                Only its leading shape is used to size the batch.
            designs: Array
                Full design cache. Ignored.
            mask: Array
                Per-pair validity mask. Ignored.

        Returns:
            tuple[None, Array, Array]
                ``(None, sampled_design, sampled_design)``. The last entry
                mirrors the "deterministic design" slot of
                ``GaussPoolingPolicy.sample``.
        """
        del designs, mask
        batch_shape = observations.shape[:-2]
        shape = (*batch_shape, self._dim)
        next_design = random.uniform(
            key=rng_key,
            shape=shape,
            minval=self.low,
            maxval=self.high,
        )
        return None, next_design, next_design


@nnx.jit
def train_gauss_pooling_policy(
    policy: GaussPoolingPolicy,
    optimizer: nnx.Optimizer,
    observations: Array,
    designs: Array,
    masks: Array,
    targets: Array,
    sign: float = 1.0,
) -> tuple[Array, Array]:
    """Take a single Adam step on a batch of decision triples.

    Args:
        policy: GaussPoolingPolicy
            Policy whose parameters will be updated.
        optimizer: nnx.Optimizer
            Optimiser wrapping ``policy``.
        observations: Array
            Per-row observation cache, shape ``(B, T + 1, obs_dim)``.
        designs: Array
            Per-row design cache, shape ``(B, T, design_dim)``.
        masks: Array
            Per-row pair-validity mask, shape ``(B, T)``.
        targets: Array
            Designs to score, shape ``(B, design_dim)``.
        sign: float
            Multiplier on the loss. Defaults to ``+1`` (gradient descent on
            ``+log_probs``); pass ``-1`` to flip the gradient direction
            (e.g. when the risk parameter $\\eta_\\alpha$ is negative).

    Returns:
        tuple[Array, Array]
            Scalar M-step loss and the global L2 gradient norm before the
            optimizer update (``optax.global_norm``).
    """

    def loss_fn(p: GaussPoolingPolicy) -> Array:
        log_probs = p.log_prob(targets, observations, designs, masks)
        return -1.0 * sign * jnp.mean(log_probs)

    loss, grads = nnx.value_and_grad(loss_fn)(policy)
    grad_norm = optax.global_norm(grads)
    optimizer.update(policy, grads)
    return loss, grad_norm
