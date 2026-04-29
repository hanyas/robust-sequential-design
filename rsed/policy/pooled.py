"""
NNX permutation-invariant deep-set Gaussian policy over (design, observation) history pairs.
"""

from __future__ import annotations

import jax.numpy as jnp
from distrax import Bijector, MultivariateNormalDiag, Transformed
from flax import nnx
from jax import Array

from rsed.policy.arch import GaussDecoder, PooledHistoryEncoder
from rsed.types import PRNGKey


class PooledGaussPolicy(nnx.Module):
    """Permutation-invariant deep-set policy: history encoder -> Gaussian + bijector.

    Mirrors RL-BOED's ``AdaptiveTanhGaussianPolicy``: a per-pair MLP encodes
    each ``(design, observation)`` pair, the encodings are masked and
    sum-pooled, and an emitter MLP produces ``(mean, log_std)`` of a base
    Gaussian which is squashed by the bijector. Stateless across timesteps:
    the policy reads the full cached history at every call rather than
    maintaining a recurrent carry.
    """

    def __init__(
        self,
        encoder: PooledHistoryEncoder,
        decoder: GaussDecoder,
        bijector: Bijector,
    ):
        """Store the encoder, Gaussian decoder, and output bijector.

        Args:
            encoder: PooledHistoryEncoder
                Permutation-invariant deep-set encoder over history pairs.
            decoder: GaussDecoder
                Maps the pooled history encoding to (mean, log_std) of the
                base Gaussian.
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

        The set policy is stateless across timesteps; the SMC loop holds the
        full history in its cache and feeds it back at every step.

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
        """Encode the cached history into a fixed-size pooled vector.

        Pair ``k`` is ``(designs[..., k, :], observations[..., k + 1, :])``,
        i.e. the design chosen at step ``k`` and the observation it produced.
        ``mask`` selects which of those pairs are valid (1.0) vs padding
        (0.0).

        Args:
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-pair validity mask, shape ``(..., T)``. Bool or float.

        Returns:
            Array
                Sum-pooled history encoding, shape ``(..., pooling_dim)``.
        """
        pair_obs = observations[..., 1:, :]
        return self.encoder(pair_obs, designs, mask.astype(designs.dtype))

    def _dist(self, hidden: Array) -> tuple[Transformed, Array]:
        mean, log_std = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        return Transformed(distribution=base, bijector=self.bijector), mean

    def sample(
        self,
        rng_key: PRNGKey,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array]:
        """Encode the cached history and sample a new design.

        Args:
            rng_key: PRNGKey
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
        rng_key: PRNGKey,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array, Array]:
        """Encode the cached history, sample a design, and return its log-prob.

        Args:
            rng_key: PRNGKey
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

    def pathwise_hidden(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Per-step pooled encodings along a trajectory.

        ``hidden[t]`` is the pool of the first ``t`` completed
        ``(design, observation)`` pairs, i.e. of
        ``(designs[1..t], observations[1..t])``. ``hidden[0]`` is zero
        (no completed pairs), ``hidden[T]`` is the pool of the full
        trajectory. A causal cumulative sum makes this $O(T)$.

        Args:
            observations: Array
                Trajectory observations, shape ``(T+1, N, obs_dim)``.
            designs: Array
                Trajectory designs, shape ``(T+1, N, design_dim)``.
                ``designs[0]`` is the initial placeholder.

        Returns:
            Array
                Per-step pooled encodings, shape ``(T+1, N, pooling_dim)``.
        """
        pair_obs = observations[1:]
        pair_designs = designs[1:]
        per_pair = self.encoder.encode_pairs(pair_obs, pair_designs)
        cum = jnp.cumsum(per_pair, axis=0)
        zeros = jnp.zeros_like(cum[:1])
        return jnp.concatenate([zeros, cum], axis=0)

    def pathwise_log_prob(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Sum log-probs of ``designs[1:]`` under the policy along a trajectory.

        At decision step ``t`` (1-indexed), the encoder consumes the completed
        pairs ``(designs[1..t-1], observations[1..t-1])`` and the decoder
        scores ``designs[t]``. A causal cumulative sum over per-pair encodings
        makes this $O(T)$ instead of $O(T^2)$.

        Args:
            observations: Array
                Trajectory observations, shape ``(T+1, N, obs_dim)``.
                ``observations[0]`` is the initial state.
            designs: Array
                Trajectory designs, shape ``(T+1, N, design_dim)``.
                ``designs[0]`` is the (typically zero) initial placeholder;
                ``designs[1:]`` are the designs to be scored.

        Returns:
            Array
                Per-sequence summed log-probabilities, shape ``(N,)``.
        """
        hidden_all = self.pathwise_hidden(observations, designs)
        hidden = hidden_all[:-1]
        pair_designs = designs[1:]

        means, log_stds = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds))
        dist = Transformed(distribution=base, bijector=self.bijector)
        log_probs = dist.log_prob(pair_designs)
        return jnp.sum(log_probs, axis=0)


@nnx.jit
def train_pooled_gauss_policy(
    policy: PooledGaussPolicy,
    optimizer: nnx.Optimizer,
    observations: Array,
    designs: Array,
    masks: Array,
    targets: Array,
    sign: float = 1.0,
) -> Array:
    """Take a single Adam step on a batch of decision triples.

    Each row is one ``(trajectory, step)`` decision triple: the encoder sees
    the row's full observation/design cache plus its row-specific ``mask``,
    and the loss is the mean log-probability of the row's ``target``.

    The policy and optimizer state are mutated in place.

    Args:
        policy: PooledGaussPolicy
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
        Array
            Scalar M-step loss.
    """

    def loss_fn(p: PooledGaussPolicy) -> Array:
        log_probs = p.log_prob(targets, observations, designs, masks)
        return -1.0 * sign * jnp.mean(log_probs)

    loss, grads = nnx.value_and_grad(loss_fn)(policy)
    optimizer.update(policy, grads)
    return loss
