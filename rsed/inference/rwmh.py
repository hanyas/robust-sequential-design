from __future__ import annotations

from typing import Callable

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.inference.tilting import log_alpha_target
from rsed.inference.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


def make_iso_proposal(scale: float = 0.1) -> Callable:
    """Isotropic Gaussian random-walk proposal factory.

    Args:
        scale: float
            Standard deviation of the proposal noise.

    Returns:
        Callable
            ``proposal(rng_key, particles, weights) -> proposals``;
            ``weights`` is accepted for interface parity and ignored.
    """

    def proposal(rng_key: Array, particles: Array, _weights: Array) -> Array:
        return particles + scale * random.normal(rng_key, particles.shape)

    return proposal


def make_cov_proposal(scale: float = 1.0) -> Callable:
    """Random-walk proposal preconditioned on the cloud covariance.

    Computes the weighted empirical covariance of the given particles
    and proposes ``particles + scale * eps @ sqrt(cov).T``. Symmetric,
    so no Hastings correction is needed.

    Args:
        scale: float
            Multiplier on the covariance square root.

    Returns:
        Callable
            ``proposal(rng_key, particles, weights) -> proposals``.
    """

    def proposal(rng_key: Array, particles: Array, weights: Array) -> Array:
        mu = jnp.einsum("n,nd->d", weights, particles)
        divisor = jnp.sum(weights) - jnp.sum(weights**2) / jnp.sum(weights)
        covar = jnp.einsum("n,ni,nj->ij", weights, particles - mu, particles - mu) / divisor

        eig_vals, eig_vecs = jnp.linalg.eigh(covar)
        sqrt_eig_vals = jnp.sqrt(jnp.maximum(eig_vals, 1e-8))
        sqrt_covar = eig_vecs * sqrt_eig_vals

        eps = random.normal(rng_key, particles.shape)
        return particles + scale * eps @ sqrt_covar.T

    return proposal


class RandomWalkKernel:
    """Symmetric random-walk MH rejuvenation kernel in theta-space.

    Targets the alpha-tilted posterior via ``log_alpha_target``; the
    proposal must be symmetric, so the plain Metropolis ratio applies.
    """

    name = "random_walk_mh"

    def __init__(self, proposal_fn: Callable, num_moves: int):
        self.proposal_fn = proposal_fn
        self.num_moves = int(num_moves)

    def apply(
        self,
        rng_key: Array,
        alpha: float,
        prior: Prior,
        likelihood: Likelihood,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]:
        proposal_fn = self.proposal_fn
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            proposals = proposal_fn(prop_key, particles, belief.weights)

            current_log_target = log_prior + alpha * cumulative_loglik
            proposal_log_target, proposal_ll, proposal_lp = jax.vmap(
                lambda theta: log_alpha_target(
                    alpha=alpha,
                    prior=prior,
                    likelihood=likelihood,
                    theta=theta,
                    observations=observations,
                    designs=designs,
                    time_index=time_index,
                )
            )(proposals)

            log_accept = proposal_log_target - current_log_target
            uniforms = random.uniform(unif_key, (num_particles,))
            accept = jnp.log(uniforms) < log_accept

            particles = jnp.where(accept[:, None], proposals, particles)
            log_prior = jnp.where(accept, proposal_lp, log_prior)
            cumulative_loglik = jnp.where(accept, proposal_ll, cumulative_loglik)
            accepted = accepted + accept.astype(jnp.float32)

            return particles, log_prior, cumulative_loglik, accepted

        particles, log_prior, cumulative_loglik, accepted = jax.lax.fori_loop(
            lower=0,
            upper=num_moves,
            body_fun=body,
            init_val=(
                belief.particles,
                belief.log_prior,
                belief.cumulative_loglik,
                jnp.zeros(num_particles),
            ),
        )
        new_belief = belief._replace(
            particles=particles,
            log_prior=log_prior,
            cumulative_loglik=cumulative_loglik,
        )
        move_acceptance = jnp.mean(accepted) / float(num_moves)
        return new_belief, move_acceptance


class LogRandomWalkKernel:
    """Random-walk MH on ``u = log theta`` for positive-constrained parameters.

    The walk runs in log-space with a symmetric proposal, so the plain
    Metropolis acceptance ratio is exact; the change-of-variables
    Jacobian lives in the transformed target
    ``log pi(u) = log_prior(exp(u)) + alpha * loglik(exp(u)) + sum_i u_i``.
    This replaces the earlier log-space proposal in theta-space, whose
    missing proposal Jacobian tilted the stationary distribution by
    ``prod_i theta_i^{-1}``.

    ``proposal_fn`` receives the *log*-particles, so a plain symmetric
    theta-space proposal factory (e.g. ``make_cov_proposal``) adapts its
    covariance to log-space automatically.
    """

    name = "log_random_walk_mh"

    def __init__(self, proposal_fn: Callable, num_moves: int):
        self.proposal_fn = proposal_fn
        self.num_moves = int(num_moves)

    def apply(
        self,
        rng_key: Array,
        alpha: float,
        prior: Prior,
        likelihood: Likelihood,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]:
        proposal_fn = self.proposal_fn
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        def body(move_idx: int, carry):
            log_particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            log_proposals = proposal_fn(prop_key, log_particles, belief.weights)

            current_log_target = log_prior + alpha * cumulative_loglik + jnp.sum(log_particles, axis=-1)
            proposal_log_target, proposal_ll, proposal_lp = jax.vmap(
                lambda theta: log_alpha_target(
                    alpha=alpha,
                    prior=prior,
                    likelihood=likelihood,
                    theta=theta,
                    observations=observations,
                    designs=designs,
                    time_index=time_index,
                )
            )(jnp.exp(log_proposals))
            proposal_log_target = proposal_log_target + jnp.sum(log_proposals, axis=-1)

            log_accept = proposal_log_target - current_log_target
            uniforms = random.uniform(unif_key, (num_particles,))
            accept = jnp.log(uniforms) < log_accept

            log_particles = jnp.where(accept[:, None], log_proposals, log_particles)
            log_prior = jnp.where(accept, proposal_lp, log_prior)
            cumulative_loglik = jnp.where(accept, proposal_ll, cumulative_loglik)
            accepted = accepted + accept.astype(jnp.float32)

            return log_particles, log_prior, cumulative_loglik, accepted

        log_particles, log_prior, cumulative_loglik, accepted = jax.lax.fori_loop(
            lower=0,
            upper=num_moves,
            body_fun=body,
            init_val=(
                jnp.log(belief.particles),
                belief.log_prior,
                belief.cumulative_loglik,
                jnp.zeros(num_particles),
            ),
        )
        new_belief = belief._replace(
            particles=jnp.exp(log_particles),
            log_prior=log_prior,
            cumulative_loglik=cumulative_loglik,
        )
        move_acceptance = jnp.mean(accepted) / float(num_moves)
        return new_belief, move_acceptance


def create_random_walk_kernel(
    proposal_fn: Callable,
    num_moves: int = 4,
) -> Kernel:
    """Build a symmetric theta-space random-walk MH kernel.

    Args:
        proposal_fn: Callable
            Symmetric proposal ``(rng_key, particles, weights) -> proposals``.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``.
    """
    return RandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)


def create_log_random_walk_kernel(
    proposal_fn: Callable,
    num_moves: int = 4,
) -> Kernel:
    """Build the log-space random-walk MH kernel for positive parameters.

    Args:
        proposal_fn: Callable
            Symmetric proposal applied to the log-particles (e.g.
            ``make_cov_proposal``).
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``.
    """
    return LogRandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)


def _random_walk_flatten(kernel: RandomWalkKernel):
    return (), (kernel.proposal_fn, kernel.num_moves)


def _random_walk_unflatten(aux, children):
    proposal_fn, num_moves = aux
    return RandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)


def _log_random_walk_flatten(kernel: LogRandomWalkKernel):
    return (), (kernel.proposal_fn, kernel.num_moves)


def _log_random_walk_unflatten(aux, children):
    proposal_fn, num_moves = aux
    return LogRandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)


jax.tree_util.register_pytree_node(RandomWalkKernel, _random_walk_flatten, _random_walk_unflatten)
jax.tree_util.register_pytree_node(LogRandomWalkKernel, _log_random_walk_flatten, _log_random_walk_unflatten)
