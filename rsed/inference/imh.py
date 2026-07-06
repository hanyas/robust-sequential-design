from __future__ import annotations

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from rsed.inference.tilting import log_alpha_target
from rsed.inference.types import Kernel
from rsed.proposals.types import HistoryProposal
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


def cloud_gaussian_moments(
    particles: Array,
    weights: Array,
    scale: float,
    jitter: float,
) -> tuple[Array, Array]:
    """Weighted Gaussian moment-match of a particle cloud.

    Computes the weighted mean and the Cholesky factor of the weighted
    covariance (with the same effective-sample-size divisor as
    ``make_cov_proposal``), inflated by ``scale`` and regularised by
    ``jitter`` on the diagonal.

    Args:
        particles: Array
            Particle cloud, shape (M, dim).
        weights: Array
            Normalised particle weights, shape (M,).
        scale: float
            Multiplier on the matched standard deviations.
        jitter: float
            Diagonal regulariser added to the covariance before the
            Cholesky factorisation.

    Returns:
        tuple[Array, Array]
            ``(mean, chol)`` of the matched Gaussian.
    """
    dim = particles.shape[-1]
    mu = jnp.einsum("n,nd->d", weights, particles)
    divisor = jnp.sum(weights) - jnp.sum(weights**2) / jnp.sum(weights)
    covar = jnp.einsum("n,ni,nj->ij", weights, particles - mu, particles - mu) / divisor
    covar = scale**2 * covar + jitter * jnp.eye(dim)
    return mu, jnp.linalg.cholesky(covar)


def full_gaussian_log_prob(x: Array, mean: Array, chol: Array) -> Array:
    """Multivariate Gaussian log-density from a Cholesky factor.

    Used for the forward/reverse proposal terms of the independence-MH
    acceptance ratio.

    Args:
        x: Array
            Evaluation points, shape (..., dim).
        mean: Array
            Mean, shape (dim,).
        chol: Array
            Lower-triangular Cholesky factor of the covariance,
            shape (dim, dim).

    Returns:
        Array
            Log-density, shape (...).
    """
    dim = x.shape[-1]
    diff = x - mean
    solved = solve_triangular(chol, diff.reshape(-1, dim).T, lower=True)
    quadratic = jnp.sum(jnp.square(solved), axis=0).reshape(diff.shape[:-1])
    log_det = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol)))
    return -0.5 * (quadratic + log_det + dim * jnp.log(2.0 * jnp.pi))


class IndependenceKernel:
    """Moment-matched Gaussian independence-MH rejuvenation kernel.

    Fits a Gaussian to the entry cloud (weighted mean and covariance,
    frozen for the whole move sweep) and proposes i.i.d. draws from it,
    correcting with the asymmetric Hastings ratio against the
    alpha-tilted target from ``log_alpha_target``. With cloud-only
    conditioning this is the closed-form weighted-MLE proposal — the
    non-neural baseline any learned independence proposal must beat.
    """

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

        mu, chol = cloud_gaussian_moments(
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
    """Moment-matched independence MH on ``u = log theta`` for positive parameters.

    The proposal Gaussian is matched to the log-particles and frozen at
    entry; the chain runs in u-space against the transformed target
    ``log pi(u) = log_prior(exp(u)) + alpha * loglik(exp(u)) + sum_i u_i``,
    mirroring ``LogRandomWalkKernel``'s Jacobian convention, with the
    independence Hastings correction on top.
    """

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
        mu, chol = cloud_gaussian_moments(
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
    """Independence-MH kernel using a history-conditioned proposal.

    The trainable sibling of ``IndependenceKernel``: same alpha-tilted
    Hastings acceptance, but the proposal is an ``nnx.Module`` carried as
    pytree children so its parameters stay live across jitted sweeps.
    """

    name = "learned_independence_mh"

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
    proposal: HistoryProposal,
    num_moves: int = 4,
) -> Kernel:
    """Create a trainable learned independence-MH kernel.

    Args:
        proposal: HistoryProposal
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
