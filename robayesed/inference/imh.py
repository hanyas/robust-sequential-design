"""Independent Metropolis-Hastings rejuvenation kernels: moment-matched, log-space, and learned."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax import random

from robayesed.inference.statistics import full_gaussian_log_prob
from robayesed.inference.statistics import weighted_moments
from robayesed.inference.tilting import log_alpha_target
from robayesed.inference.types import Kernel
from robayesed.objectives import Objective
from robayesed.objectives import tilted_log_density
from robayesed.proposal.types import ParameterProposal
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


class IndependentKernel:
    """Moment-matched Gaussian independent-MH rejuvenation kernel."""

    name = "independent_mh"

    def __init__(self, scale: float, jitter: float, num_moves: int):
        """Store the moment-matching settings and the move count.

        Args:
            scale: float
                Multiplier on the matched standard deviations.
            jitter: float
                Diagonal regulariser on the matched covariance.
            num_moves: int
                MH moves per rejuvenation call.
        """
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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Run ``num_moves`` independent MH moves from the moment-matched Gaussian.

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

            current_log_target = tilted_log_density(log_prior, cumulative_loglik, alpha, objective)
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


class LogIndependentKernel:
    """Moment-matched independent MH on ``u = log theta`` for positive parameters."""

    name = "log_independent_mh"

    def __init__(self, scale: float, jitter: float, num_moves: int):
        """Store the log-space moment-matching settings and the move count.

        Args:
            scale: float
                Multiplier on the matched log-space standard deviations.
            jitter: float
                Diagonal regulariser on the matched covariance.
            num_moves: int
                MH moves per rejuvenation call.
        """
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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Run ``num_moves`` independent MH moves from a Gaussian moment-matched in log-space.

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

            current_log_target = tilted_log_density(log_prior, cumulative_loglik, alpha, objective) + jnp.sum(
                log_particles, axis=-1
            )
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


def create_independent_kernel(
    scale: float = 1.0,
    jitter: float = 1e-6,
    num_moves: int = 4,
) -> Kernel:
    """Build a moment-matched Gaussian independent-MH kernel.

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
    return IndependentKernel(scale=scale, jitter=jitter, num_moves=num_moves)


def create_log_independent_kernel(
    scale: float = 1.0,
    jitter: float = 1e-6,
    num_moves: int = 4,
) -> Kernel:
    """Build the log-space independent-MH kernel for positive parameters.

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
    return LogIndependentKernel(scale=scale, jitter=jitter, num_moves=num_moves)


def _independent_flatten(kernel: IndependentKernel):
    """Flatten the kernel into no children and its static configuration."""
    return (), (kernel.scale, kernel.jitter, kernel.num_moves)


def _independent_unflatten(aux, children):
    """Rebuild the kernel from its static configuration."""
    scale, jitter, num_moves = aux
    return IndependentKernel(scale=scale, jitter=jitter, num_moves=num_moves)


def _log_independent_flatten(kernel: LogIndependentKernel):
    """Flatten the kernel into no children and its static configuration."""
    return (), (kernel.scale, kernel.jitter, kernel.num_moves)


def _log_independent_unflatten(aux, children):
    """Rebuild the kernel from its static configuration."""
    scale, jitter, num_moves = aux
    return LogIndependentKernel(scale=scale, jitter=jitter, num_moves=num_moves)


jax.tree_util.register_pytree_node(IndependentKernel, _independent_flatten, _independent_unflatten)
jax.tree_util.register_pytree_node(LogIndependentKernel, _log_independent_flatten, _log_independent_unflatten)


class LearnedIndependentKernel:
    """Independent-MH kernel using a history-conditioned proposal."""

    name = "learned_independent_mh"

    def __init__(
        self,
        proposal: ParameterProposal | None,
        num_moves: int,
        *,
        graphdef=None,
        state=None,
    ):
        """Store the proposal, or its graph definition and state when rebuilt from a pytree.

        Args:
            proposal: ParameterProposal | None
                Live proposal module, or None inside a transformed kernel.
            num_moves: int
                MH moves per rejuvenation call.
            graphdef:
                Proposal graph definition; derived from ``proposal`` when one is given.
            state:
                Proposal state used when ``proposal`` is None.
        """
        if proposal is not None:
            graphdef, _ = nnx.split(proposal)
        self.proposal = proposal
        self.num_moves = int(num_moves)
        self.graphdef = graphdef
        self.state = state

    @property
    def module(self) -> ParameterProposal:
        """Live proposal module; raises inside a transformed kernel."""
        if self.proposal is None:
            raise RuntimeError("the live proposal module is unavailable inside a transformed kernel")
        return self.proposal

    def _current_state(self):
        """Live proposal state, or the stored state inside a transformed kernel."""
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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Run ``num_moves`` independent MH moves from the history-conditioned proposal.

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
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        if self.graphdef is None:
            raise RuntimeError("the learned kernel has no proposal graph definition")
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

            current_log_target = tilted_log_density(log_prior, cumulative_loglik, alpha, objective)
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


def create_learned_independent_kernel(
    proposal: ParameterProposal,
    num_moves: int = 4,
) -> LearnedIndependentKernel:
    """Create a trainable learned independent-MH kernel.

    Args:
        proposal: ParameterProposal
            History-conditioned proposal over theta.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        LearnedIndependentKernel
            Trainable SMC rejuvenation kernel.
    """
    return LearnedIndependentKernel(proposal=proposal, num_moves=num_moves)


def _learned_independent_flatten(kernel: LearnedIndependentKernel):
    """Flatten the kernel into its proposal state and its static graph definition."""
    return (kernel._current_state(),), (kernel.graphdef, kernel.num_moves)


def _learned_independent_unflatten(aux, children):
    """Rebuild a transformed kernel from its proposal state."""
    graphdef, num_moves = aux
    (state,) = children
    return LearnedIndependentKernel(
        proposal=None,
        num_moves=num_moves,
        graphdef=graphdef,
        state=state,
    )


jax.tree_util.register_pytree_node(
    LearnedIndependentKernel,
    _learned_independent_flatten,
    _learned_independent_unflatten,
)
