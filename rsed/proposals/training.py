"""Training routines for history-conditioned proposals."""

from __future__ import annotations

from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.proposals.types import ParameterProposal
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.utils import batch_data


@nnx.jit
def train_parameter_proposal(
    proposal: ParameterProposal,
    optimizer: nnx.Optimizer,
    particles: Array,
    weights: Array,
    observations: Array,
    designs: Array,
    masks: Array,
) -> tuple[Array, Array]:
    """Fit one weighted proposal batch; mutates proposal and optimizer.

    Args:
        proposal: ParameterProposal
            Proposal module to update.
        optimizer: nnx.Optimizer
            Optimizer for ``proposal``.
        particles: Array
            Particle clouds, shape ``(B, M, param_dim)``.
        weights: Array
            Normalized particle weights, shape ``(B, M)``.
        observations: Array
            Observation caches, shape ``(B, T + 1, obs_dim)``.
        designs: Array
            Design caches, shape ``(B, T, design_dim)``.
        masks: Array
            Valid-transition masks, shape ``(B, T)``.

    Returns:
        tuple[Array, Array]
            Loss and gradient norm.
    """

    def loss_fn(p: ParameterProposal) -> Array:
        def row_nll(theta, w, obs, des, mask):
            log_probs = p.log_prob(theta, obs, des, mask)
            return -jnp.sum(w * log_probs)

        return jnp.mean(jax.vmap(row_nll)(particles, weights, observations, designs, masks))

    loss, grads = nnx.value_and_grad(loss_fn)(proposal)
    grad_norm = optax.global_norm(grads)
    optimizer.update(proposal, grads)
    return loss, grad_norm


def train_gauss_pooling_proposal(
    proposal: ParameterProposal,
    optimizer: nnx.Optimizer,
    particles: Array,
    weights: Array,
    observations: Array,
    designs: Array,
    masks: Array,
) -> tuple[Array, Array]:
    """Backward-compatible alias for :func:`train_parameter_proposal`.

    Args:
        proposal: ParameterProposal
            Proposal module to update.
        optimizer: nnx.Optimizer
            Optimizer for ``proposal``.
        particles: Array
            Particle clouds, shape ``(B, M, param_dim)``.
        weights: Array
            Normalized particle weights, shape ``(B, M)``.
        observations: Array
            Observation caches, shape ``(B, T + 1, obs_dim)``.
        designs: Array
            Design caches, shape ``(B, T, design_dim)``.
        masks: Array
            Valid-transition masks, shape ``(B, T)``.

    Returns:
        tuple[Array, Array]
            Loss and gradient norm.
    """
    return train_parameter_proposal(
        proposal=proposal,
        optimizer=optimizer,
        particles=particles,
        weights=weights,
        observations=observations,
        designs=designs,
        masks=masks,
    )


def train_flow_pooling_proposal(
    proposal: ParameterProposal,
    optimizer: nnx.Optimizer,
    particles: Array,
    weights: Array,
    observations: Array,
    designs: Array,
    masks: Array,
) -> tuple[Array, Array]:
    """Alias for training flow proposals with the generic proposal objective.

    Args:
        proposal: ParameterProposal
            Flow proposal module to update.
        optimizer: nnx.Optimizer
            Optimizer for ``proposal``.
        particles: Array
            Particle clouds, shape ``(B, M, param_dim)``.
        weights: Array
            Normalized particle weights, shape ``(B, M)``.
        observations: Array
            Observation caches, shape ``(B, T + 1, obs_dim)``.
        designs: Array
            Design caches, shape ``(B, T, design_dim)``.
        masks: Array
            Valid-transition masks, shape ``(B, T)``.

    Returns:
        tuple[Array, Array]
            Loss and gradient norm.
    """
    return train_parameter_proposal(
        proposal=proposal,
        optimizer=optimizer,
        particles=particles,
        weights=weights,
        observations=observations,
        designs=designs,
        masks=masks,
    )


def train_gauss_pooling_step(
    proposal: ParameterProposal,
    optimizer: nnx.Optimizer,
    particles: Array,
    weights: Array,
    observations: Array,
    designs: Array,
    masks: Array,
) -> tuple[Array, Array]:
    """Fit a learned random-walk step proposal from paired particles.

    Args:
        proposal: ParameterProposal
            Step proposal module to update.
        optimizer: nnx.Optimizer
            Optimizer for ``proposal``.
        particles: Array
            Particle clouds, shape ``(B, M, param_dim)``.
        weights: Array
            Normalized particle weights, shape ``(B, M)``.
        observations: Array
            Observation caches, shape ``(B, T + 1, obs_dim)``.
        designs: Array
            Design caches, shape ``(B, T, design_dim)``.
        masks: Array
            Valid-transition masks, shape ``(B, T)``.

    Returns:
        tuple[Array, Array]
            Loss and gradient norm.
    """
    shift = particles.shape[1] // 2
    differences = particles - jnp.roll(particles, shift, axis=1)
    pair_weights = weights * jnp.roll(weights, shift, axis=1)
    pair_weights = pair_weights / jnp.maximum(jnp.sum(pair_weights, axis=1, keepdims=True), 1e-12)
    return train_gauss_pooling_proposal(
        proposal=proposal,
        optimizer=optimizer,
        particles=differences,
        weights=pair_weights,
        observations=observations,
        designs=designs,
        masks=masks,
    )


def pretrain_gauss_pooling_proposal(
    rng_key: Array,
    proposal: ParameterProposal,
    prior: Prior,
    likelihood: Likelihood,
    *,
    num_time_steps: int,
    num_trajectories: int,
    num_epochs: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    max_gradient_norm: float = 10.0,
    design_low: float = -1.0,
    design_high: float = 1.0,
    callback: Callable | None = None,
) -> Array:
    """Backward-compatible alias for :func:`pretrain_parameter_proposal`.

    Args:
        rng_key: Array
            Random key.
        proposal: ParameterProposal
            Proposal module to update.
        prior: Prior
            Prior over theta.
        likelihood: Likelihood
            Generative likelihood.
        num_time_steps: int
            Simulated horizon.
        num_trajectories: int
            Number of simulated trajectories.
        num_epochs: int
            Number of training epochs.
        batch_size: int
            Trajectories per batch.
        learning_rate: float
            Adam learning rate.
        max_gradient_norm: float
            Gradient clipping norm.
        design_low: float
            Lower uniform-design bound.
        design_high: float
            Upper uniform-design bound.
        callback: Callable | None
            Optional ``callback(epoch, loss)``.

    Returns:
        Array
            Per-epoch losses.
    """
    return pretrain_parameter_proposal(
        rng_key=rng_key,
        proposal=proposal,
        prior=prior,
        likelihood=likelihood,
        num_time_steps=num_time_steps,
        num_trajectories=num_trajectories,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_gradient_norm=max_gradient_norm,
        design_low=design_low,
        design_high=design_high,
        callback=callback,
    )


def pretrain_flow_pooling_proposal(
    rng_key: Array,
    proposal: ParameterProposal,
    prior: Prior,
    likelihood: Likelihood,
    *,
    num_time_steps: int,
    num_trajectories: int,
    num_epochs: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    max_gradient_norm: float = 10.0,
    design_low: float = -1.0,
    design_high: float = 1.0,
    callback: Callable | None = None,
) -> Array:
    """Alias for pretraining flow proposals with the generic objective.

    Args:
        rng_key: Array
            Random key.
        proposal: ParameterProposal
            Flow proposal module to update.
        prior: Prior
            Prior over theta.
        likelihood: Likelihood
            Generative likelihood.
        num_time_steps: int
            Simulated horizon.
        num_trajectories: int
            Number of simulated trajectories.
        num_epochs: int
            Number of training epochs.
        batch_size: int
            Trajectories per batch.
        learning_rate: float
            Adam learning rate.
        max_gradient_norm: float
            Gradient clipping norm.
        design_low: float
            Lower uniform-design bound.
        design_high: float
            Upper uniform-design bound.
        callback: Callable | None
            Optional ``callback(epoch, loss)``.

    Returns:
        Array
            Per-epoch losses.
    """
    return pretrain_parameter_proposal(
        rng_key=rng_key,
        proposal=proposal,
        prior=prior,
        likelihood=likelihood,
        num_time_steps=num_time_steps,
        num_trajectories=num_trajectories,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_gradient_norm=max_gradient_norm,
        design_low=design_low,
        design_high=design_high,
        callback=callback,
    )


def pretrain_parameter_proposal(
    rng_key: Array,
    proposal: ParameterProposal,
    prior: Prior,
    likelihood: Likelihood,
    *,
    num_time_steps: int,
    num_trajectories: int,
    num_epochs: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    max_gradient_norm: float = 10.0,
    design_low: float = -1.0,
    design_high: float = 1.0,
    callback: Callable | None = None,
) -> Array:
    """Pretrain a proposal on prior-predictive trajectories and prefixes.

    Args:
        rng_key: Array
            Random key.
        proposal: ParameterProposal
            Proposal module to update.
        prior: Prior
            Prior over theta.
        likelihood: Likelihood
            Generative likelihood.
        num_time_steps: int
            Simulated horizon.
        num_trajectories: int
            Number of simulated trajectories.
        num_epochs: int
            Number of training epochs.
        batch_size: int
            Trajectories per batch.
        learning_rate: float
            Adam learning rate.
        max_gradient_norm: float
            Gradient clipping norm.
        design_low: float
            Lower uniform-design bound.
        design_high: float
            Upper uniform-design bound.
        callback: Callable | None
            Optional ``callback(epoch, loss)``.

    Returns:
        Array
            Per-epoch losses.
    """
    theta_key, init_key, design_key, sim_key, batch_key = random.split(rng_key, 5)

    thetas = prior.sample(theta_key, sample_shape=(num_trajectories,))
    init_obs = jax.vmap(likelihood.init)(random.split(init_key, num_trajectories))
    designs = random.uniform(
        design_key,
        (num_trajectories, num_time_steps, likelihood.design_dim),
        minval=design_low,
        maxval=design_high,
    )

    def rollout(theta, first_obs, trajectory_designs, key):
        def step(obs, args):
            step_key, design = args
            next_obs = likelihood.sample(step_key, theta, obs, design)
            return next_obs, next_obs

        _, next_observations = jax.lax.scan(
            f=step,
            init=first_obs,
            xs=(random.split(key, num_time_steps), trajectory_designs),
        )
        return jnp.concatenate([first_obs[None], next_observations], axis=0)

    observations = jax.vmap(rollout)(
        thetas,
        init_obs,
        designs,
        random.split(sim_key, num_trajectories),
    )

    optimizer = nnx.Optimizer(
        proposal,
        optax.chain(
            optax.clip_by_global_norm(max_gradient_norm),
            optax.adam(learning_rate),
        ),
        wrt=nnx.Param,
    )

    epoch_losses = []
    for epoch in range(num_epochs):
        losses = []
        batch_indices = batch_data(random.fold_in(batch_key, epoch), num_trajectories, batch_size)
        for batch_idx in batch_indices:
            loss = _pretrain_step(
                proposal,
                optimizer,
                thetas[batch_idx],
                observations[batch_idx],
                designs[batch_idx],
            )
            losses.append(loss)
        epoch_losses.append(jnp.mean(jnp.stack(losses)))
        if callback is not None:
            callback(epoch + 1, epoch_losses[-1])
    return jnp.stack(epoch_losses)


@nnx.jit
def _pretrain_step(
    proposal: ParameterProposal,
    optimizer: nnx.Optimizer,
    thetas: Array,
    observations: Array,
    designs: Array,
) -> Array:
    """One update on mean prefix negative log-likelihood.

    Args:
        proposal: ParameterProposal
            Proposal module to update.
        optimizer: nnx.Optimizer
            Optimizer for ``proposal``.
        thetas: Array
            Generating parameters, shape ``(B, param_dim)``.
        observations: Array
            Observation caches, shape ``(B, T + 1, obs_dim)``.
        designs: Array
            Design caches, shape ``(B, T, design_dim)``.

    Returns:
        Array
            Batch loss.
    """

    def loss_fn(p: ParameterProposal) -> Array:
        def trajectory_nll(theta, obs, des):
            return -jnp.mean(p.prefix_log_prob(theta, obs, des))

        return jnp.mean(jax.vmap(trajectory_nll)(thetas, observations, designs))

    loss, grads = nnx.value_and_grad(loss_fn)(proposal)
    optimizer.update(proposal, grads)
    return loss
