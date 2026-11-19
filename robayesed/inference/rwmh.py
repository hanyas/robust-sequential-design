"""Random-walk Metropolis-Hastings rejuvenation kernels in theta-space, log-space, and with learned steps."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax import random

from robayesed.inference.tilting import log_alpha_target
from robayesed.inference.types import Kernel
from robayesed.objectives import Objective
from robayesed.objectives import tilted_log_density
from robayesed.proposal.types import ParameterProposal
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


class RandomWalkKernel:
    """Symmetric random-walk MH rejuvenation kernel in theta-space."""

    name = "random_walk_mh"

    def __init__(self, proposal_fn: Callable, num_moves: int):
        """Store the proposal and the move count.

        Args:
            proposal_fn: Callable
                Symmetric proposal ``(rng_key, particles, weights) -> proposals``.
            num_moves: int
                MH moves per rejuvenation call.
        """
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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Run ``num_moves`` random-walk MH moves against the alpha-tilted target.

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
        proposal_fn = self.proposal_fn
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            proposals = proposal_fn(prop_key, particles, belief.weights)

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
    """Random-walk MH on ``u = log theta`` for positive-constrained parameters."""

    name = "log_random_walk_mh"

    def __init__(self, proposal_fn: Callable, num_moves: int):
        """Store the proposal and the move count.

        Args:
            proposal_fn: Callable
                Symmetric proposal applied to the log-particles.
            num_moves: int
                MH moves per rejuvenation call.
        """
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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Run ``num_moves`` log-space random-walk MH moves against the alpha-tilted target.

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
        proposal_fn = self.proposal_fn
        num_moves = self.num_moves
        num_particles = belief.particles.shape[0]

        def body(move_idx: int, carry):
            log_particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            log_proposals = proposal_fn(prop_key, log_particles, belief.weights)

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
    """Flatten the kernel into no children and its static configuration."""
    return (), (kernel.proposal_fn, kernel.num_moves)


def _random_walk_unflatten(aux, children):
    """Rebuild the kernel from its static configuration."""
    proposal_fn, num_moves = aux
    return RandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)


def _log_random_walk_flatten(kernel: LogRandomWalkKernel):
    """Flatten the kernel into no children and its static configuration."""
    return (), (kernel.proposal_fn, kernel.num_moves)


def _log_random_walk_unflatten(aux, children):
    """Rebuild the kernel from its static configuration."""
    proposal_fn, num_moves = aux
    return LogRandomWalkKernel(proposal_fn=proposal_fn, num_moves=num_moves)


jax.tree_util.register_pytree_node(RandomWalkKernel, _random_walk_flatten, _random_walk_unflatten)
jax.tree_util.register_pytree_node(LogRandomWalkKernel, _log_random_walk_flatten, _log_random_walk_unflatten)


class LearnedRandomWalkKernel:
    """Random-walk MH kernel using a learned step proposal."""

    name = "learned_random_walk_mh"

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
        """Run ``num_moves`` MH moves with learned random-walk steps against the alpha-tilted target.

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
    proposal: ParameterProposal,
    num_moves: int = 4,
) -> LearnedRandomWalkKernel:
    """Create a trainable learned random-walk MH kernel.

    Args:
        proposal: ParameterProposal
            History-conditioned proposal over theta increments.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        LearnedRandomWalkKernel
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
    """Flatten the kernel into its proposal state and its static graph definition."""
    return (kernel._current_state(),), (kernel.graphdef, kernel.num_moves)


def _learned_random_walk_unflatten(aux, children):
    """Rebuild a transformed kernel from its proposal state."""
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
