"""
Amortized independence-MH proposal learning for the inner tilted filter:
a history-conditioned Gaussian proposal, the MH kernel that uses it, and
the weighted maximum-likelihood training step that fits it to tilted
particle clouds produced by the nested SMC sweep.
"""

from __future__ import annotations

from typing import Sequence

from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import MultivariateNormalTri
from distrax import Transformed
from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.arch import PooledTransitionEncoder
from rsed.inference.tilting import log_alpha_target
from rsed.inference.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


class HistoryGaussProposal(nnx.Module):
    r"""History-conditioned Gaussian independence proposal over theta.

    Encodes the raw design-outcome history with a
    :class:`PooledTransitionEncoder`, decodes a base Gaussian standardised
    by ``loc`` / ``scale``, and optionally pushes it through an output
    bijector for constrained parameters. The trainable parameters are
    global: one shared proposal serves every filter replicate, outer
    particle, inner particle, and time step, conditioned on local
    history.

    The base covariance is diagonal by default; with
    ``full_covariance=True`` a third head fills the strictly-lower
    triangle of a Cholesky factor, letting the proposal represent
    posterior correlations — the acceptance ceiling of a diagonal
    approximation to a correlated target is strictly below one no matter
    how well it is trained.

    At initialisation the heads output near zero, so the proposal starts
    close to $\mathcal{N}(\text{loc}, \text{diag}(\text{scale}^2))$ in
    the unconstrained space — pass the prior's location and scale there
    to warm-start at (approximately) the prior.
    """

    def __init__(
        self,
        encoder: PooledTransitionEncoder,
        hidden_dim: Sequence[int],
        param_dim: int,
        loc: Array,
        scale: Array,
        *,
        bijector: Bijector | None = None,
        full_covariance: bool = False,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the trunk and the Gaussian heads.

        Args:
            encoder: PooledTransitionEncoder
                Masked set encoder over transition triples.
            hidden_dim: Sequence[int]
                Widths of the trunk's hidden layers.
            param_dim: int
                Dimensionality of theta in the unconstrained space.
            loc: Array
                Per-dim location standardising the base Gaussian mean,
                shape (param_dim,).
            scale: Array
                Per-dim scale standardising the base Gaussian mean and
                standard deviation, shape (param_dim,).
            bijector: Bijector | None
                Invertible map from the unconstrained space to the theta
                support (e.g. a ``Block``-wrapped exp for positive
                parameters). ``None`` proposes in theta-space directly.
            full_covariance: bool
                If True, add a head for the strictly-lower Cholesky
                entries so the base Gaussian carries a full covariance;
                otherwise the covariance is diagonal.
            init_log_std: float
                Bias initialisation for the log-std head, in standardised
                units.
            min_log_std: float
                Lower clamp applied to the log-std head.
            max_log_std: float
                Upper clamp applied to the log-std head.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = encoder.dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.encoder = encoder
        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, param_dim, rngs=rngs)
        self.head_log_std = nnx.Linear(
            d,
            param_dim,
            bias_init=nnx.initializers.constant(float(init_log_std)),
            rngs=rngs,
        )
        if full_covariance:
            self.head_tril = nnx.Linear(d, param_dim * (param_dim - 1) // 2, rngs=rngs)
        else:
            self.head_tril = None

        self.loc = nnx.data(jnp.asarray(loc))
        self.scale = nnx.data(jnp.asarray(scale))
        self.bijector = nnx.data(bijector)

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.param_dim = int(param_dim)

    @property
    def dim(self) -> int:
        return self.param_dim

    def dist(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ):
        """Build the proposal distribution for a given history.

        Args:
            observations: Array
                Full observation cache, shape ``(..., T + 1, obs_dim)``.
            designs: Array
                Full design cache, shape ``(..., T, design_dim)``.
            mask: Array
                Per-triple validity mask, shape ``(..., T)``.

        Returns:
            distrax.Distribution
                Proposal distribution with batch shape ``(...)`` and
                event shape ``(param_dim,)``.
        """
        x = self.encoder(observations, designs, mask)
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.loc + self.scale * self.head_mean(x)
        log_std = jnp.clip(self.head_log_std(x), self.min_log_std, self.max_log_std)
        std = jnp.exp(log_std)

        if self.head_tril is None:
            base = MultivariateNormalDiag(loc=mean, scale_diag=self.scale * std)
        else:
            dim = self.param_dim
            rows, cols = jnp.tril_indices(dim, k=-1)
            tril = jnp.zeros((*x.shape[:-1], dim, dim))
            tril = tril.at[..., rows, cols].set(self.head_tril(x))
            tril = tril.at[..., jnp.arange(dim), jnp.arange(dim)].set(std)
            base = MultivariateNormalTri(loc=mean, scale_tri=self.scale[:, None] * tril)

        if self.bijector is None:
            return base
        return Transformed(distribution=base, bijector=self.bijector)

    def log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Score theta under the proposal at a given history.

        Args:
            theta: Array
                Parameters to score, shape (..., param_dim); leading axes
                broadcast against the proposal's sample shape.
            observations: Array
                Full observation cache, shape (T + 1, obs_dim).
            designs: Array
                Full design cache, shape (T, design_dim).
            mask: Array
                Per-triple validity mask, shape (T,).

        Returns:
            Array
                Log-density of ``theta``, shape (...).
        """
        return self.dist(observations, designs, mask).log_prob(theta)

    def sample_and_log_prob(
        self,
        rng_key: Array,
        num_samples: int,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[Array, Array]:
        """Draw proposals for a given history and return their log-probs.

        Args:
            rng_key: Array
                Random key for the draws.
            num_samples: int
                Number of proposals M.
            observations: Array
                Full observation cache, shape (T + 1, obs_dim).
            designs: Array
                Full design cache, shape (T, design_dim).
            mask: Array
                Per-triple validity mask, shape (T,).

        Returns:
            tuple[Array, Array]
                Proposals (M, param_dim) and their log-probs (M,).
        """
        dist = self.dist(observations, designs, mask)
        return dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_samples,))


class LearnedIndependenceKernel:
    """Independence-MH rejuvenation kernel driven by a learned proposal.

    Owns the live proposal module and satisfies
    :class:`rsed.inference.types.TrainableKernel`, so training loops
    detect it on the belief dynamics and fit it — via
    :func:`train_history_gauss_proposal` — without further wiring.

    The module itself never enters traced code: the kernel is a pytree
    whose children are the proposal's *current* parameter state — read
    off the live module each time the kernel crosses a jit boundary —
    while the static graph definition rides in the aux data. In-place
    optimiser updates are therefore visible to the next jitted sweep
    automatically; nothing needs rebuilding, and no stale snapshot can
    exist. (Storing the module in static aux instead would bake the
    parameters into the compiled trace as constants.) Instances
    reconstructed inside traced code carry the traced state and no
    module; only ``apply`` runs there.

    The Hastings correction makes the kernel target-preserving for every
    value of the proposal parameters: a badly trained proposal mixes
    poorly but cannot bias the alpha-tilted posterior.
    """

    name = "learned_independence_mh"

    def __init__(
        self,
        proposal: HistoryGaussProposal | None,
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
    def module(self) -> HistoryGaussProposal:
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
        dist = proposal.dist(observations, designs, mask)

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, log_r_current, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            proposals, log_r_proposal = dist.sample_and_log_prob(
                seed=prop_key,
                sample_shape=(num_particles,),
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
                dist.log_prob(belief.particles),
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
    proposal: HistoryGaussProposal,
    num_moves: int = 4,
) -> Kernel:
    """Build a learned independence-MH kernel owning a proposal module.

    The kernel presents the module's current parameters at every jit
    boundary, so in-place training updates propagate to downstream
    sweeps without any rebuilding.

    Args:
        proposal: HistoryGaussProposal
            History-conditioned proposal module.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``; satisfies
            ``rsed.inference.types.TrainableKernel``.
    """
    return LearnedIndependenceKernel(proposal=proposal, num_moves=num_moves)


def _learned_independence_flatten(kernel: LearnedIndependenceKernel):
    return (kernel._current_state(),), (kernel.graphdef, kernel.num_moves)


def _learned_independence_unflatten(aux, children):
    graphdef, num_moves = aux
    (state,) = children
    return LearnedIndependenceKernel(proposal=None, num_moves=num_moves, graphdef=graphdef, state=state)


jax.tree_util.register_pytree_node(
    LearnedIndependenceKernel,
    _learned_independence_flatten,
    _learned_independence_unflatten,
)


class LearnedRandomWalkKernel:
    r"""Random-walk MH rejuvenation kernel with a learned step distribution.

    Proposes ``theta' = theta + delta`` with ``delta`` drawn from a
    history-conditioned Gaussian step model — the amortised counterpart
    of ``make_cov_proposal``: instead of reading the step shape off the
    current cloud's moments (which are garbage exactly when the cloud
    has degenerated), it reads the raw history. The step model may carry
    a small learned drift, so acceptance uses the full Hastings ratio
    with the forward/backward step densities; both are evaluations of
    one shared history-conditioned distribution, so no extra network
    passes are needed per particle.

    Compared to :class:`LearnedIndependenceKernel`, local steps degrade
    gracefully where an amortised global fit fails totally: a mis-fitted
    step scale lowers acceptance smoothly, while a mis-fitted
    independence proposal can trap particles outright. The price is
    diffusive mixing — repairs take several moves instead of one.

    The step proposal must be constructed with ``loc=0`` (steps are
    increments, not locations) and without a bijector: steps are added
    in theta-space, so constrained parameters need an unconstrained
    parameterisation. Owns the live module and satisfies
    :class:`rsed.inference.types.TrainableKernel`, fitted via
    :func:`train_history_gauss_step`; the parameter state is exposed
    as pytree children exactly like :class:`LearnedIndependenceKernel` —
    see there for the liveness mechanics.
    """

    name = "learned_random_walk_mh"

    def __init__(
        self,
        proposal: HistoryGaussProposal | None,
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
    def module(self) -> HistoryGaussProposal:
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
        dist = proposal.dist(observations, designs, mask)

        def body(move_idx: int, carry):
            particles, log_prior, cumulative_loglik, accepted = carry

            key = random.fold_in(rng_key, move_idx)
            prop_key, unif_key = random.split(key)
            steps, log_r_forward = dist.sample_and_log_prob(
                seed=prop_key,
                sample_shape=(num_particles,),
            )
            proposals = particles + steps
            log_r_reverse = dist.log_prob(-steps)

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
    proposal: HistoryGaussProposal,
    num_moves: int = 4,
) -> Kernel:
    """Build a learned preconditioned random-walk MH kernel.

    The given module models the random-walk *increment*, not theta
    itself: construct it with ``loc`` zero, ``scale`` around the prior
    scale (or smaller), and no bijector.

    Args:
        proposal: HistoryGaussProposal
            History-conditioned step model.
        num_moves: int
            MH moves per rejuvenation call.

    Returns:
        Kernel
            The move kernel consumed by ``SMCBeliefDynamics``; satisfies
            ``rsed.inference.types.TrainableKernel``.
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
    return LearnedRandomWalkKernel(proposal=None, num_moves=num_moves, graphdef=graphdef, state=state)


jax.tree_util.register_pytree_node(
    LearnedRandomWalkKernel,
    _learned_random_walk_flatten,
    _learned_random_walk_unflatten,
)


@nnx.jit
def train_history_gauss_proposal(
    proposal: HistoryGaussProposal,
    optimizer: nnx.Optimizer,
    particles: Array,
    weights: Array,
    observations: Array,
    designs: Array,
    masks: Array,
) -> tuple[Array, Array]:
    """Take a single Adam step on the weighted proposal log-likelihood.

    Minimises the amortised weighted maximum-likelihood surrogate
    ``-mean_rows sum_m W^m log r_psi(theta^m | history)``, fitting the
    proposal to the alpha-tilted clouds without differentiating through
    the filter. The proposal and optimizer state are mutated in place.

    Args:
        proposal: HistoryGaussProposal
            Proposal whose parameters will be updated.
        optimizer: nnx.Optimizer
            Optimiser wrapping ``proposal``.
        particles: Array
            Per-row belief particles, shape (B, M, param_dim).
        weights: Array
            Per-row normalised belief weights, shape (B, M).
        observations: Array
            Per-row observation caches, shape (B, T + 1, obs_dim).
        designs: Array
            Per-row design caches, shape (B, T, design_dim).
        masks: Array
            Per-row transition validity masks, shape (B, T).

    Returns:
        tuple[Array, Array]
            Scalar loss and the global L2 gradient norm before the
            optimizer update.
    """

    def loss_fn(p: HistoryGaussProposal) -> Array:
        def row_nll(theta, w, obs, des, mask):
            log_probs = p.log_prob(theta, obs, des, mask)
            return -jnp.sum(w * log_probs)

        return jnp.mean(jax.vmap(row_nll)(particles, weights, observations, designs, masks))

    loss, grads = nnx.value_and_grad(loss_fn)(proposal)
    grad_norm = optax.global_norm(grads)
    optimizer.update(proposal, grads)
    return loss, grad_norm


def train_history_gauss_step(
    proposal: HistoryGaussProposal,
    optimizer: nnx.Optimizer,
    particles: Array,
    weights: Array,
    observations: Array,
    designs: Array,
    masks: Array,
) -> tuple[Array, Array]:
    r"""Take a single Adam step fitting a step model to within-cloud differences.

    Trains the random-walk increment distribution used by
    :class:`LearnedRandomWalkKernel`: pairs particle ``m`` with particle
    ``m + M/2`` (mod ``M``; the half-cloud offset avoids the
    adjacent-clone bias of systematic resampling) and runs weighted MLE
    of the step distribution on the differences with normalised product
    weights — matching, in expectation, a zero-mean Gaussian with twice
    the tilted posterior covariance, the classic random-walk
    preconditioner, amortised over histories. Delegates to
    :func:`train_history_gauss_proposal` on the transformed rows; the
    proposal is mutated in place.

    Args:
        proposal: HistoryGaussProposal
            Step model whose parameters will be updated.
        optimizer: nnx.Optimizer
            Optimiser wrapping ``proposal``.
        particles: Array
            Per-row belief particles, shape (B, M, param_dim).
        weights: Array
            Per-row normalised belief weights, shape (B, M).
        observations: Array
            Per-row observation caches, shape (B, T + 1, obs_dim).
        designs: Array
            Per-row design caches, shape (B, T, design_dim).
        masks: Array
            Per-row transition validity masks, shape (B, T).

    Returns:
        tuple[Array, Array]
            Scalar loss and the global L2 gradient norm.
    """
    shift = particles.shape[1] // 2
    differences = particles - jnp.roll(particles, shift, axis=1)
    pair_weights = weights * jnp.roll(weights, shift, axis=1)
    pair_weights = pair_weights / jnp.maximum(
        jnp.sum(pair_weights, axis=1, keepdims=True), 1e-12
    )
    return train_history_gauss_proposal(
        proposal=proposal,
        optimizer=optimizer,
        particles=differences,
        weights=pair_weights,
        observations=observations,
        designs=designs,
        masks=masks,
    )
