"""Metropolis-adjusted Langevin (MALA) rejuvenation kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.inference.statistics import gaussian_log_prob
from robayesed.inference.tilting import log_alpha_target
from robayesed.inference.types import Kernel
from robayesed.objectives import Objective
from robayesed.objectives import tilted_log_density
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


class MALAKernel:
    """Metropolis-adjusted Langevin rejuvenation kernel."""

    name = "mala"

    def __init__(self, step_size: float, num_moves: int):
        """Store the Langevin step size and the move count.

        Args:
            step_size: float
                Langevin step size.
            num_moves: int
                MH moves per rejuvenation call.
        """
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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Run ``num_moves`` MALA moves against the alpha-tilted target.

        Args:
            rng_key: Array
                Random key.
            alpha: float
                Robustness parameter.
            prior: Prior
                Prior distribution over theta.
            likelihood: Likelihood
                Observation model.
            belief: SMCBelief
                Belief whose particles are moved; its weights are kept.
            observations: Array
                Observation trajectory, shape (T + 1, obs_dim).
            designs: Array
                Design trajectory, shape (T, design_dim).
            time_index: int
                Number of completed transitions included in the target.
            objective: Objective
                Sibson tempers only the likelihood; Arimoto tempers prior and likelihood.

        Returns:
            tuple[SMCBelief, Array]
                Moved belief and the mean per-move acceptance rate.
        """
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
                objective=objective,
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
                    objective=objective,
                )
            )(proposals)

            current_log_target = tilted_log_density(log_prior, cumulative_loglik, alpha, objective)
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
    """Flatten the kernel into no children and its static configuration."""
    return (), (kernel.step_size, kernel.num_moves)


def _mala_unflatten(aux, children):
    """Rebuild the kernel from its static configuration."""
    step_size, num_moves = aux
    return MALAKernel(step_size=step_size, num_moves=num_moves)


jax.tree_util.register_pytree_node(MALAKernel, _mala_flatten, _mala_unflatten)
