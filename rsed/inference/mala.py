from __future__ import annotations

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.inference.tilting import log_alpha_target
from rsed.inference.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


def gaussian_log_prob(x: Array, mean: Array, step_size: float) -> Array:
    """Isotropic Gaussian log-density with standard deviation ``step_size``.

    Used for the forward/reverse proposal terms of the MALA acceptance
    ratio.

    Args:
        x: Array
            Evaluation point, shape (..., dim).
        mean: Array
            Mean, shape (..., dim).
        step_size: float
            Standard deviation shared by all dimensions.

    Returns:
        Array
            Log-density, shape (...).
    """
    dim = x.shape[-1]
    variance = step_size**2
    quadratic = jnp.sum(jnp.square(x - mean), axis=-1) / variance
    return -0.5 * (quadratic + dim * jnp.log(2.0 * jnp.pi * variance))


class MALAKernel:
    """Metropolis-adjusted Langevin rejuvenation kernel.

    Proposes along the gradient of the alpha-tilted log-target and
    corrects with the asymmetric-proposal MH ratio built from
    ``gaussian_log_prob``.
    """

    name = "mala"

    def __init__(self, step_size: float, num_moves: int):
        self.step_size = float(step_size)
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
        step_size = self.step_size
        num_moves = self.num_moves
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

            log_q_forward = gaussian_log_prob(proposals, forward_drift, step_size)
            log_q_reverse = gaussian_log_prob(particles, reverse_drift, step_size)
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


def create_mala_kernel(
    step_size: float = 0.05,
    num_moves: int = 4,
) -> Kernel:
    """Build a MALA rejuvenation kernel.

    Args:
        step_size: float
            Langevin step size; the drift is ``0.5 * step_size**2 * grad``
            and the noise scale is ``step_size``.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``.
    """
    return MALAKernel(step_size=step_size, num_moves=num_moves)


def _mala_flatten(kernel: MALAKernel):
    return (), (kernel.step_size, kernel.num_moves)


def _mala_unflatten(aux, children):
    step_size, num_moves = aux
    return MALAKernel(step_size=step_size, num_moves=num_moves)


jax.tree_util.register_pytree_node(MALAKernel, _mala_flatten, _mala_unflatten)
