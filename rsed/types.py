from __future__ import annotations

from typing import Any, Callable, NamedTuple, Protocol, runtime_checkable

import chex
import distrax
from flax.core import FrozenDict
from jax import Array

PRNGKey = chex.PRNGKey
Carry = tuple[Array, ...]
Parameters = dict[str, Any] | FrozenDict[str, Any]


class SMCBelief(NamedTuple):
    """Represents the state of the SMC belief particle filter.

    This class encapsulates the particle approximation of an alpha-tilted
    posterior belief, maintained and updated sequentially as new observations
    arrive.

    Attributes:
        particles (Array): parameter particles.
        log_weights (Array): normalised log importance weights.
        weights (Array): normalised importance weights.
        ancestors (Array): resampling indices from the last resample step.
        log_prior (Array): log prior evaluated at each particle.
        cumulative_loglik (Array): cumulative log-likelihood per particle,
            used to recover nominal weights from alpha-tilted ones.
    """

    particles: Array
    log_weights: Array
    weights: Array
    ancestors: Array
    log_prior: Array
    cumulative_loglik: Array


class GaussianBelief(NamedTuple):
    """Represents a Gaussian approximation of a posterior belief.

    Used in the conjugate (Kalman) filter as a closed-form alternative to SMC.

    Attributes:
        mean (Array): posterior mean.
        cov (Array): posterior covariance.
    """

    mean: Array
    cov: Array


class Cache(NamedTuple):
    """Pre-allocated buffers for the full observation and design histories.

    Carried through the SMC scan and filled incrementally via .at[t].set().
    Used by the IBIS belief update kernel which requires the full trajectory.

    Observations include the initial state at index 0, matching the Julia
    InsideOutSMC layout: observations[0] = x_0, observations[t] = x_t.

    Attributes:
        observations (Array): accumulated observations, (T+1, N, obs_dim).
        designs (Array): accumulated designs, (T, N, design_dim).
    """

    observations: Array
    designs: Array


class Particles(NamedTuple):
    """Represents a collection of trajectory particles for SMC-based MDP control.

    Each particle carries the recurrent policy state, the current observation,
    and the most recent design. It is the basic unit propagated through the SMC
    forward sweep.

    Attributes:
        carry (list[Carry]): recurrent policy carry state for each particle.
        observations (Array): current observations.
        designs (Array): most recent designs (actions).
    """

    carry: list[Carry]
    observations: Array
    designs: Array


class History(NamedTuple):
    """Represents the weighted particle cloud produced by the SMC forward sweep.

    Accumulates one entry per time step. After smc_for_mdp, observations has
    length T+1 while all other fields have length T.

    Attributes:
        particles (Particles): particles at each time step.
        log_weights (Array): normalised log importance weights.
        weights (Array): normalised importance weights.
        ancestors (Array): resampling indices recorded at each step.
        rewards (Array): per-particle rewards at each step.
    """

    particles: Particles
    log_weights: Array
    weights: Array
    ancestors: Array
    rewards: Array


class HistoryInfo(NamedTuple):
    """Holds per-step diagnostics from the SMC history filter.

    Attributes:
        ess (Array): effective sample size at this step.
        resampled (Array): whether resampling was triggered at this step.
    """

    ess: Array
    resampled: Array


class BeliefMoments(NamedTuple):
    """Holds weighted posterior statistics computed from SMC particles.

    Attributes:
        mean (Array): weighted posterior mean.
        var (Array): weighted posterior variance.
        quantiles (Array): weighted posterior quantiles.
    """

    mean: Array
    var: Array
    quantiles: Array


class BeliefInfo(NamedTuple):
    """Holds per-step diagnostics produced during an SMC belief update.

    Attributes:
        ess (Array): effective sample size after reweighting.
        resampled (Array): whether resampling was triggered at this step.
        move_acceptance (Array): MCMC move acceptance rate; NaN if no move was made.
    """

    ess: Array
    resampled: Array
    move_acceptance: Array


@runtime_checkable
class Prior(Protocol):
    def log_prob(self, theta: Array) -> Array:
        r"""Evaluate $\log p(\theta)$."""

    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        r"""Sample from $p(\theta)$."""


class GenericPrior(NamedTuple):
    """A prior defined by arbitrary sample and log_prob callables.

    Attributes:
        sample (Callable): (rng_key, sample_shape) -> Array.
        log_prob (Callable): (theta,) -> scalar.
    """

    sample: Callable[[PRNGKey, tuple[int, ...]], Array]
    log_prob: Callable[[Array], Array]


class GaussianPrior(NamedTuple):
    r"""The Gaussian prior $p(\theta) = \mathcal{N}(\mu, \Sigma)$.

    Attributes:
        mean (Array): prior mean $\mu$.
        cov (Array): prior covariance $\Sigma$.
    """

    mean: Array
    cov: Array

    def _dist(self):
        return distrax.MultivariateNormalFullCovariance(
            loc=self.mean,
            scale_full_covariance=self.cov,
        )

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)

    def to_belief(self) -> GaussianBelief:
        return GaussianBelief(mean=self.mean, cov=self.cov)


@runtime_checkable
class Likelihood(Protocol):
    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array

    def log_prob(self, next_observation: Array, theta: Array, observation: Array, design: Array) -> Array:
        r"""Compute $\log p(x_{t+1} \mid x_t, \xi_t, \theta)$."""

    def sample(self, rng_key: PRNGKey, theta: Array, observation: Array, design: Array) -> Array:
        r"""Sample from $p(x_{t+1} \mid x_t, \xi_t, \theta)$."""


class GenericLikelihood(NamedTuple):
    """A likelihood defined by arbitrary sample and log_prob callables.

    Attributes:
        obs_dim (int): dimension of the observation space.
        theta_dim (int): dimension of the parameter space.
        design_dim (int): dimension of the design space.
        init_obs (Array): initial observation $x_0$.
        sample (Callable): (rng_key, theta, observation, design) -> next_observation.
        log_prob (Callable): (next_observation, theta, observation, design) -> scalar.
    """

    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array
    sample: Callable
    log_prob: Callable


class ConjugateLikelihood(NamedTuple):
    """A linear-Gaussian likelihood exposing sufficient statistics for Kalman updates.

    Extends GenericLikelihood with a statistics() method returning the matrices
    $(H, h, R)$ of the linear observation model
    $x_{t+1} = H\\theta + h + \\varepsilon$, $\\varepsilon \\sim \\mathcal{N}(0, R)$.

    Attributes:
        obs_dim (int): dimension of the observation space.
        theta_dim (int): dimension of the parameter space.
        design_dim (int): dimension of the design space.
        init_obs (Array): initial observation $x_0$.
        sample (Callable): (rng_key, theta, observation, design) -> next_observation.
        log_prob (Callable): (next_observation, theta, observation, design) -> scalar.
        statistics (Callable): (observation, design) -> (H, h, R).
    """

    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array
    sample: Callable
    log_prob: Callable
    statistics: Callable


class ApplyKernel(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        alpha: float,
        prior: Any,
        likelihood: Any,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]:
        """Apply an MCMC move step to refresh particles after resampling."""


class Kernel(NamedTuple):
    """A named MCMC kernel bundling an identifier and an apply callable.

    Attributes:
        name (str): human-readable kernel identifier.
        apply (ApplyKernel): the kernel callable.
    """

    name: str
    apply: ApplyKernel


class InitializeBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Parameters:
        r"""Initialise parameters of a belief-conditioned policy $\pi_\phi$."""


class ResetBeliefPolicy(Protocol):
    def __call__(self, batch_size: int) -> Any:
        r"""Reset the carry state of a belief-conditioned policy."""


class SampleBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[Any, Array, Array]:
        r"""Sample from $\pi_\phi(\xi_t \mid b_t)$."""


class LogProbBeliefPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        r"""Compute $\log \pi_\phi(\xi_t \mid b_t)$."""


class SampleAndLogProbBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[Any, Array, Array, Array]:
        r"""Sample from $\pi_\phi(\xi_t \mid b_t)$ and compute its log density."""


class MeanBeliefPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        r"""Compute the mean design $\mathbb{E}_{\pi_\phi}[\xi_t \mid b_t]$."""


class EntropyBeliefPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
    ) -> Array:
        r"""Compute the entropy $H[\pi_\phi]$."""


class InitializeRecurrentPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        obs_dim: int,
        design_dim: int,
        batch_size: int,
    ) -> Parameters:
        r"""Initialise the parameters of a recurrent policy $\pi_\phi$."""


class ResetRecurrentPolicy(Protocol):
    def __call__(self, batch_size: int) -> Carry:
        r"""Reset the RNN carry state of a recurrent policy."""


class SampleRecurrentPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> tuple[Carry, Array, Array]:
        r"""Sample from $\pi_\phi(\xi_t \mid x_t, \xi_{t-1}, z_t)$."""


class LogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> Array:
        r"""Compute $\log \pi_\phi(\xi_t \mid x_t, \xi_{t-1}, z_t)$."""


class CarryAndLogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> tuple[Carry, Array]:
        r"""Advance carry and compute $\log \pi_\phi(\xi_t \mid x_t, \xi_{t-1}, z_t)$."""


class PathwiseLogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Compute $\sum_t \log \pi_\phi(\xi_t \mid x_t, \xi_{t-1}, z_t)$ over a full trajectory."""


class SampleAndLogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> tuple[Carry, Array, Array, Array]:
        r"""Sample from $\pi_\phi(\xi_t \mid x_t, \xi_{t-1}, z_t)$ and compute its log density."""


class MeanRecurrentPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> Array:
        r"""Compute the mean design $\mathbb{E}_{\pi_\phi}[\xi_t \mid x_t, \xi_{t-1}, z_t]$."""


class EntropyRecurrentPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
    ) -> Array:
        r"""Compute the entropy $H[\pi_\phi]$."""


class Policy(NamedTuple):
    r"""The stochastic policy $\pi_\phi$."""

    kind: str
    dim: int
    init: InitializeBeliefPolicy | InitializeRecurrentPolicy
    reset: ResetBeliefPolicy | ResetRecurrentPolicy
    sample: SampleBeliefPolicy | SampleRecurrentPolicy
    log_prob: LogProbBeliefPolicy | LogProbRecurrentPolicy
    carry_and_log_prob: CarryAndLogProbRecurrentPolicy
    pathwise_log_prob: PathwiseLogProbRecurrentPolicy
    sample_and_log_prob: SampleAndLogProbBeliefPolicy | SampleAndLogProbRecurrentPolicy
    mean: MeanBeliefPolicy | MeanRecurrentPolicy
    entropy: EntropyBeliefPolicy | EntropyRecurrentPolicy


class SSMEnv(NamedTuple):
    """Represents a state-space model environment for Bayesian inference.

    Bundles the prior, likelihood, initial condition, and dimensions needed
    to run IBIS, SMC-based inference, and policy optimisation.

    Attributes:
        name (str): human-readable environment identifier.
        obs_dim (int): observation dimension.
        theta_dim (int): parameter dimension.
        design_dim (int): design (action) dimension.
        horizon (int): number of experimental steps T.
        init_obs (Array): initial observation $x_0$.
        prior: prior distribution over $\\theta$.
        likelihood: observation model $p(x_{t+1} \\mid x_t, \\xi_t, \\theta)$.
    """

    name: str
    obs_dim: int
    theta_dim: int
    design_dim: int
    horizon: int
    init_obs: Array
    prior: Any
    likelihood: Any


class BAMDPEnv(NamedTuple):
    """Represents a belief-augmented MDP environment for robust experimental design.

    Encapsulates the predictive dynamics, information-theoretic reward, and
    belief update so that the SMC code only deals with particle mechanics.

    Attributes:
        name (str): human-readable environment identifier.
        obs_dim (int): observation dimension.
        design_dim (int): design (action) dimension.
        theta_dim (int): parameter dimension.
        horizon (int): number of experimental steps T.
        init_obs (Array): initial observation $x_0$.
        init_belief (Callable): (rng_key, num_particles) -> SMCBelief.
        dynamics_fn (Callable): (rng_key, belief, observation, design) -> next_observation.
        reward_fn (Callable): (next_observation, belief, observation, design) -> scalar.
        update_belief (Callable): (rng_key, belief, observations, designs,
            time_index) -> SMCBelief.
            Performs a single IBIS step: reweight using the latest transition
            (extracted from the cache at time_index-1), then conditionally
            resample and apply an MCMC move kernel when ESS drops below
            threshold. The full observation/design histories are passed so
            the kernel can evaluate the alpha-target density.
    """

    name: str
    obs_dim: int
    theta_dim: int
    design_dim: int
    horizon: int
    init_obs: Array
    init_belief: Callable
    update_belief: Callable
    dynamics_fn: Callable
    reward_fn: Callable


class MDPEnv(NamedTuple):
    """Represents a fully-observed MDP environment for control.

    Bundles the dynamics, reward, and initial condition needed to run
    SMC-based trajectory optimisation via score_climbing.

    Attributes:
        name (str): human-readable environment identifier.
        obs_dim (int): observation (state) dimension.
        design_dim (int): design (action) dimension.
        horizon (int): episode length T.
        init_obs (Array): initial observation $x_0$.
        dynamics_fn (Callable): transition function.
        reward_fn (Callable): reward function.
    """

    name: str
    obs_dim: int
    design_dim: int
    horizon: int
    init_obs: Array
    dynamics_fn: Callable
    reward_fn: Callable
