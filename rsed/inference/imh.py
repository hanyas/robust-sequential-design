from __future__ import annotations

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.inference.statistics import weighted_moments
from rsed.inference.statistics import full_gaussian_log_prob
from rsed.inference.tilting import log_alpha_target
from rsed.inference.types import Kernel
from rsed.proposals.types import ParameterProposal
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


class IndependenceKernel:
    """Moment-matched Gaussian independence-MH rejuvenation kernel."""

    name = "independence_mh"

    def __init__(self, scale: float, jitter: float, num_moves: int):
        self.scale = float(scale)
        self.jitter = float(jitter)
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
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        mu, chol = weighted_moments(
            particles=belief.particles,
            weights=belief.weights,
            scale=self.scale,
            jitter=self.jitter,
        )

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, log_r_current, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            eps = random.normal(prop_key, particles.shape)
            proposals = mu + eps @ chol.T
            log_r_proposal = full_gaussian_log_prob(proposals, mu, chol)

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

            log_accept = proposal_log_target + log_r_current - current_log_target - log_r_proposal
            uniforms = random.uniform(unif_key, (num_particles,))
            accept = jnp.log(uniforms) < log_accept

            particles = jnp.where(accept[:, None], proposals, particles)
            log_prior = jnp.where(accept, proposal_lp, log_prior)
            cumulative_loglik = jnp.where(accept, proposal_ll, cumulative_loglik)
            log_r_current = jnp.where(accept, log_r_proposal, log_r_current)
            accepted = accepted + accept.astype(jnp.float32)

            return particles, log_prior, cumulative_loglik, log_r_current, accepted

        particles, log_prior, cumulative_loglik, _, accepted = jax.lax.fori_loop(
            lower=0,
            upper=num_moves,
            body_fun=body,
            init_val=(
                belief.particles,
                belief.log_prior,
                belief.cumulative_loglik,
                full_gaussian_log_prob(belief.particles, mu, chol),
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


class LogIndependenceKernel:
    """Moment-matched independence MH on ``u = log theta`` for positive parameters."""

    name = "log_independence_mh"

    def __init__(self, scale: float, jitter: float, num_moves: int):
        self.scale = float(scale)
        self.jitter = float(jitter)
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
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        entry_log_particles = jnp.log(belief.particles)
        mu, chol = weighted_moments(
            particles=entry_log_particles,
            weights=belief.weights,
            scale=self.scale,
            jitter=self.jitter,
        )

        def body(move_idx: int, carry):
            log_particles, log_prior, cumulative_loglik, log_r_current, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            eps = random.normal(prop_key, log_particles.shape)
            log_proposals = mu + eps @ chol.T
            log_r_proposal = full_gaussian_log_prob(log_proposals, mu, chol)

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

            log_accept = proposal_log_target + log_r_current - current_log_target - log_r_proposal
            uniforms = random.uniform(unif_key, (num_particles,))
            accept = jnp.log(uniforms) < log_accept

            log_particles = jnp.where(accept[:, None], log_proposals, log_particles)
            log_prior = jnp.where(accept, proposal_lp, log_prior)
            cumulative_loglik = jnp.where(accept, proposal_ll, cumulative_loglik)
            log_r_current = jnp.where(accept, log_r_proposal, log_r_current)
            accepted = accepted + accept.astype(jnp.float32)

            return log_particles, log_prior, cumulative_loglik, log_r_current, accepted

        log_particles, log_prior, cumulative_loglik, _, accepted = jax.lax.fori_loop(
            lower=0,
            upper=num_moves,
            body_fun=body,
            init_val=(
                entry_log_particles,
                belief.log_prior,
                belief.cumulative_loglik,
                full_gaussian_log_prob(entry_log_particles, mu, chol),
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


def create_independence_kernel(
    scale: float = 1.0,
    jitter: float = 1e-6,
    num_moves: int = 4,
) -> Kernel:
    """Build a moment-matched Gaussian independence-MH kernel.

    Args:
        scale: float
            Multiplier on the matched standard deviations; values above
            one widen the proposal tails.
        jitter: float
            Diagonal regulariser on the matched covariance.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``.
    """
    return IndependenceKernel(scale=scale, jitter=jitter, num_moves=num_moves)


def create_log_independence_kernel(
    scale: float = 1.0,
    jitter: float = 1e-6,
    num_moves: int = 4,
) -> Kernel:
    """Build the log-space independence-MH kernel for positive parameters.

    Args:
        scale: float
            Multiplier on the matched log-space standard deviations.
        jitter: float
            Diagonal regulariser on the matched covariance.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``.
    """
    return LogIndependenceKernel(scale=scale, jitter=jitter, num_moves=num_moves)


def _independence_flatten(kernel: IndependenceKernel):
    return (), (kernel.scale, kernel.jitter, kernel.num_moves)


def _independence_unflatten(aux, children):
    scale, jitter, num_moves = aux
    return IndependenceKernel(scale=scale, jitter=jitter, num_moves=num_moves)


def _log_independence_flatten(kernel: LogIndependenceKernel):
    return (), (kernel.scale, kernel.jitter, kernel.num_moves)


def _log_independence_unflatten(aux, children):
    scale, jitter, num_moves = aux
    return LogIndependenceKernel(scale=scale, jitter=jitter, num_moves=num_moves)


jax.tree_util.register_pytree_node(IndependenceKernel, _independence_flatten, _independence_unflatten)
jax.tree_util.register_pytree_node(LogIndependenceKernel, _log_independence_flatten, _log_independence_unflatten)


class LearnedIndependenceKernel:
    """Independence-MH kernel using a history-conditioned proposal."""

    name = "learned_independence_mh"

    def __init__(
        self,
        proposal: ParameterProposal | None,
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
    def module(self) -> ParameterProposal:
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
        log_r_current = proposal.log_prob(belief.particles, observations, designs, mask)

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, log_r_current, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            proposals, log_r_proposal = proposal.sample_and_log_prob(
                prop_key,
                num_particles,
                observations,
                designs,
                mask,
            )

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

            log_accept = proposal_log_target + log_r_current - current_log_target - log_r_proposal
            uniforms = random.uniform(unif_key, (num_particles,))
            accept = jnp.log(uniforms) < log_accept

            particles = jnp.where(accept[:, None], proposals, particles)
            log_prior = jnp.where(accept, proposal_lp, log_prior)
            cumulative_loglik = jnp.where(accept, proposal_ll, cumulative_loglik)
            log_r_current = jnp.where(accept, log_r_proposal, log_r_current)
            accepted = accepted + accept.astype(jnp.float32)

            return particles, log_prior, cumulative_loglik, log_r_current, accepted

        particles, log_prior, cumulative_loglik, _, accepted = jax.lax.fori_loop(
            lower=0,
            upper=num_moves,
            body_fun=body,
            init_val=(
                belief.particles,
                belief.log_prior,
                belief.cumulative_loglik,
                log_r_current,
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


def create_learned_independence_kernel(
    proposal: ParameterProposal,
    num_moves: int = 4,
) -> Kernel:
    """Create a trainable learned independence-MH kernel.

    Args:
        proposal: ParameterProposal
            History-conditioned proposal over theta.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            Trainable SMC rejuvenation kernel.
    """
    return LearnedIndependenceKernel(proposal=proposal, num_moves=num_moves)


def _learned_independence_flatten(kernel: LearnedIndependenceKernel):
    return (kernel._current_state(),), (kernel.graphdef, kernel.num_moves)


def _learned_independence_unflatten(aux, children):
    graphdef, num_moves = aux
    (state,) = children
    return LearnedIndependenceKernel(
        proposal=None,
        num_moves=num_moves,
        graphdef=graphdef,
        state=state,
    )


jax.tree_util.register_pytree_node(
    LearnedIndependenceKernel,
    _learned_independence_flatten,
    _learned_independence_unflatten,
)
