from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.inference import log_alpha_target
from rsed.types import Kernel, Likelihood, Prior, PRNGKey, SMCBelief


def _gaussian_log_prob(x: Array, mean: Array, step_size: float) -> Array:
    dim = x.shape[-1]
    variance = step_size**2
    quadratic = jnp.sum(jnp.square(x - mean), axis=-1) / variance
    return -0.5 * (quadratic + dim * jnp.log(2.0 * jnp.pi * variance))


def create_mala_kernel(
    step_size: float = 0.05,
    num_moves: int = 4,
) -> Kernel:
    def apply(
        rng_key: PRNGKey,
        alpha: float,
        prior: Prior,
        likelihood: Likelihood,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]:
        num_particles = belief.particles.shape[0]

        def target(theta: Array) -> Array:
            log_target, _, _ = log_alpha_target(
                alpha=alpha,
                prior=prior,
                likelihood=likelihood,
                theta=theta,
                observations=observations,
                designs=designs,
                time_index=time_index,
            )
            return log_target

        grad_target = jax.grad(target)

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            grad_current = jax.vmap(grad_target)(particles)
            forward_drift = particles + 0.5 * (step_size**2) * grad_current
            proposals = forward_drift + step_size * random.normal(key, particles.shape)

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

            current_log_target = log_prior + alpha * cumulative_loglik
            grad_proposal = jax.vmap(grad_target)(proposals)
            reverse_drift = proposals + 0.5 * (step_size**2) * grad_proposal

            log_q_forward = _gaussian_log_prob(proposals, forward_drift, step_size)
            log_q_reverse = _gaussian_log_prob(particles, reverse_drift, step_size)
            log_accept = proposal_log_target + log_q_reverse - current_log_target - log_q_forward

            uniforms = random.uniform(random.fold_in(key, 11), (num_particles,))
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

    return Kernel(name="mala", apply=apply)
