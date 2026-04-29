from __future__ import annotations

from typing import Callable

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.inference.utils import log_alpha_target
from rsed.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import PRNGKey
from rsed.types import SMCBelief


def make_iso_proposal(scale: float = 0.1) -> Callable:
    def proposal(rng_key: PRNGKey, particles: Array, _weights: Array) -> Array:
        return particles + scale * random.normal(rng_key, particles.shape)

    return proposal


def make_cov_proposal(scale: float = 1.0) -> Callable:
    def proposal(rng_key: PRNGKey, particles: Array, weights: Array) -> Array:
        mu = jnp.einsum("n,nd->d", weights, particles)
        divisor = jnp.sum(weights) - jnp.sum(weights**2) / jnp.sum(weights)
        covar = jnp.einsum("n,ni,nj->ij", weights, particles - mu, particles - mu) / divisor

        eig_vals, eig_vecs = jnp.linalg.eigh(covar)
        sqrt_eig_vals = jnp.sqrt(jnp.maximum(eig_vals, 1e-8))
        sqrt_covar = eig_vecs * sqrt_eig_vals

        eps = random.normal(rng_key, particles.shape)
        return particles + scale * eps @ sqrt_covar.T

    return proposal


def make_log_cov_proposal(scale: float = 1.0) -> Callable:
    def proposal(rng_key: PRNGKey, particles: Array, weights: Array) -> Array:
        log_particles = jnp.log(particles)
        mu = jnp.einsum("n,nd->d", weights, log_particles)
        divisor = jnp.sum(weights) - jnp.sum(weights**2) / jnp.sum(weights)
        covar = jnp.einsum("n,ni,nj->ij", weights, log_particles - mu, log_particles - mu) / divisor

        eig_vals, eig_vecs = jnp.linalg.eigh(covar)
        sqrt_eig_vals = jnp.sqrt(jnp.maximum(eig_vals, 1e-8))
        sqrt_covar = eig_vecs * sqrt_eig_vals

        eps = random.normal(rng_key, particles.shape)
        return jnp.exp(log_particles + scale * eps @ sqrt_covar.T)

    return proposal


class RandomWalkKernel:
    name = "random_walk_mh"

    def __init__(self, proposal_fn: Callable, num_moves: int):
        self.proposal_fn = proposal_fn
        self.num_moves = int(num_moves)

    def apply(
        self,
        rng_key: PRNGKey,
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


def create_random_walk_kernel(
    proposal_fn: Callable,
    num_moves: int = 4,
) -> Kernel:
    return RandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)
