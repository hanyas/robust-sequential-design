from __future__ import annotations

from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.inference.tilting import log_alpha_target
from rsed.inference.types import Kernel
from rsed.proposals.types import HistoryProposal
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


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


class LearnedRandomWalkKernel:
    """Random-walk MH kernel using a learned step proposal.

    The trainable sibling of ``RandomWalkKernel``: the step distribution
    is an ``nnx.Module`` carried as pytree children (so its parameters
    stay live across jitted sweeps), and the asymmetric Hastings ratio
    ``log q(-step) - log q(step)`` keeps the alpha-tilted target exact.
    """

    name = "learned_random_walk_mh"

    def __init__(
        self,
        proposal: HistoryProposal | None,
        num_moves: int,
        *,
        graphdef=None,
        state=None,
    ):
        if proposal is not None:
            graphdef, _ = nnx.split(proposal)
        self.proposal = proposal
        self.num_moves = int(num_moves)
        self.graphdef = graphdef
        self.state = state

    @property
    def module(self) -> HistoryProposal:
        return self.proposal

    def _current_state(self):
        if self.proposal is None:
            return self.state
        return nnx.state(self.proposal)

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
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        proposal = nnx.merge(self.graphdef, self._current_state())
        mask = (jnp.arange(designs.shape[-2]) < time_index).astype(designs.dtype)

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            steps, log_r_forward = proposal.sample_and_log_prob(
                rng_key=prop_key,
                num_samples=num_particles,
                observations=observations,
                designs=designs,
                mask=mask,
            )
            proposals = particles + steps
            log_r_reverse = proposal.log_prob(-steps, observations, designs, mask)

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

            log_accept = proposal_log_target + log_r_reverse - current_log_target - log_r_forward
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


def create_learned_random_walk_kernel(
    proposal: HistoryProposal,
    num_moves: int = 4,
) -> Kernel:
    """Create a trainable learned random-walk MH kernel.

    Args:
        proposal: HistoryProposal
            History-conditioned proposal over theta increments.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            Trainable SMC rejuvenation kernel.
    """
    if proposal.bijector is not None:
        raise ValueError(
            "the learned random-walk kernel adds steps in theta-space; "
            "construct its step proposal without a bijector and handle "
            "constrained parameters in an unconstrained parameterisation."
        )
    return LearnedRandomWalkKernel(proposal=proposal, num_moves=num_moves)


def _learned_random_walk_flatten(kernel: LearnedRandomWalkKernel):
    return (kernel._current_state(),), (kernel.graphdef, kernel.num_moves)


def _learned_random_walk_unflatten(aux, children):
    graphdef, num_moves = aux
    (state,) = children
    return LearnedRandomWalkKernel(
        proposal=None,
        num_moves=num_moves,
        graphdef=graphdef,
        state=state,
    )


jax.tree_util.register_pytree_node(
    LearnedRandomWalkKernel,
    _learned_random_walk_flatten,
    _learned_random_walk_unflatten,
)
