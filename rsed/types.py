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
    """Particle approximation of an alpha-tilted posterior belief.

    Maintained and updated sequentially as new observations arrive.

    Attributes:
        particles: Array
            Parameter particles.
        log_weights: Array
            Normalised log importance weights.
        weights: Array
            Normalised importance weights.
        ancestors: Array
            Resampling indices from the last resample step.
        log_prior: Array
            Log prior evaluated at each particle.
        cumulative_loglik: Array
            Cumulative log-likelihood per particle, used to recover
            nominal weights from alpha-tilted ones.
    """

    particles: Array
    log_weights: Array
    weights: Array
    ancestors: Array
    log_prior: Array
    cumulative_loglik: Array


class GaussianBelief(NamedTuple):
    """Gaussian approximation of a posterior belief.

    Used in the conjugate (Kalman) filter as a closed-form alternative to SMC.

    Attributes:
        mean: Array
            Posterior mean.
        cov: Array
            Posterior covariance.
    """

    mean: Array
    cov: Array


class Cache(NamedTuple):
    """Pre-allocated buffers for the full observation and design histories.

    Used to avoid repeated memory allocation during the SMC forward sweep.

    Attributes:
        observations: Array
            Accumulated observations, (T+1, N, obs_dim).
        designs: Array
            Accumulated designs, (T, N, design_dim).
    """

    observations: Array
    designs: Array


class Particles(NamedTuple):
    """Collection of trajectory particles for SMC-based MDP control.

    Each particle carries the recurrent policy state, the current observation,
    and the most recent design.

    Attributes:
        carry: list[Carry]
            Recurrent policy carry state for each particle.
        observations: Array
            Current observations.
        designs: Array
            Most recent designs (actions).
    """

    carry: list[Carry]
    observations: Array
    designs: Array


class History(NamedTuple):
    """Weighted particle cloud produced by the SMC forward sweep.

    Accumulates one entry per time step. After smc_for_mdp, observations has
    length T+1 while all other fields have length T.

    Attributes:
        particles: Particles
            Particles at each time step.
        log_weights: Array
            Normalised log importance weights.
        weights: Array
            Normalised importance weights.
        ancestors: Array
            Resampling indices recorded at each step.
        rewards: Array
            Per-particle rewards at each step.
    """

    particles: Particles
    log_weights: Array
    weights: Array
    ancestors: Array
    rewards: Array


class HistoryInfo(NamedTuple):
    """Per-step diagnostics from the SMC history filter.

    Attributes:
        ess: Array
            Effective sample size at this step.
        resampled: Array
            Whether resampling was triggered at this step.
    """

    ess: Array
    resampled: Array


class BeliefMoments(NamedTuple):
    """Weighted posterior statistics computed from SMC particles.

    Attributes:
        mean: Array
            Weighted posterior mean.
        var: Array
            Weighted posterior variance.
        quantiles: Array
            Weighted posterior quantiles.
    """

    mean: Array
    var: Array
    quantiles: Array


class BeliefInfo(NamedTuple):
    """Per-step diagnostics produced during an SMC belief update.

    Attributes:
        ess: Array
            Effective sample size after reweighting.
        resampled: Array
            Whether resampling was triggered at this step.
        move_acceptance: Array
            MCMC move acceptance rate; NaN if no move was made.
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
        sample: Callable
            (rng_key, sample_shape) -> Array.
        log_prob: Callable
            (theta,) -> scalar.
    """

    sample: Callable[[PRNGKey, tuple[int, ...]], Array]
    log_prob: Callable[[Array], Array]


class GaussianPrior(NamedTuple):
    r"""The Gaussian prior $p(\theta) = \mathcal{N}(\mu, \Sigma)$.

    Attributes:
        mean: Array
            Prior mean $\mu$.
        cov: Array
            Prior covariance $\Sigma$.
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
        obs_dim: int
            Dimension of the observation space.
        theta_dim: int
            Dimension of the parameter space.
        design_dim: int
            Dimension of the design space.
        init_obs: Array
            Initial observation $x_0$.
        sample: Callable
            (rng_key, theta, observation, design) -> next_observation.
        log_prob: Callable
            (next_observation, theta, observation, design) -> scalar.
    """

    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array
    sample: Callable
    log_prob: Callable


class ConjugateLikelihood(NamedTuple):
    r"""Linear-Gaussian likelihood with sufficient statistics for Kalman updates.

    Extends GenericLikelihood with a statistics() method returning the matrices
    $(H, h, R)$ of the linear observation model
    $x_{t+1} = H\theta + h + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, R)$.

    Attributes:
        obs_dim: int
            Dimension of the observation space.
        theta_dim: int
            Dimension of the parameter space.
        design_dim: int
            Dimension of the design space.
        init_obs: Array
            Initial observation $x_0$.
        sample: Callable
            (rng_key, theta, observation, design) -> next_observation.
        log_prob: Callable
            (next_observation, theta, observation, design) -> scalar.
        statistics: Callable
            (observation, design) -> (H, h, R).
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
        name: str
            Human-readable kernel identifier.
        apply: ApplyKernel
            The kernel callable.
    """

    name: str
    apply: ApplyKernel


class InitializeBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> Parameters:
        r"""Initialise parameters of a belief-conditioned policy $\pi_\phi(\xi_t \mid b_t, x_t)$."""


class ResetBeliefPolicy(Protocol):
    def __call__(self, batch_size: int) -> Any:
        r"""Reset the carry state of a belief-conditioned policy."""


class SampleBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array]:
        r"""Sample from $\pi_\phi(\xi_t \mid b_t, x_t)$."""


class LogProbBeliefPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        r"""Compute $\log \pi_\phi(\xi_t \mid b_t, x_t)$."""


class SampleAndLogProbBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array, Array]:
        r"""Sample from $\pi_\phi(\xi_t \mid b_t, x_t)$ and compute its log density."""


class MeanBeliefPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        belief: SMCBelief,
        observation: Array,
    ) -> Array:
        r"""Compute the mean design $\mathbb{E}_{\pi_\phi}[\xi_t \mid b_t, x_t]$."""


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
    ) -> tuple[Carry, Array]:
        r"""Advance carry and compute the mean design $\mathbb{E}_{\pi_\phi}[\xi_t \mid x_t, \xi_{t-1}, z_t]$."""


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
    sample_and_log_prob: SampleAndLogProbBeliefPolicy | SampleAndLogProbRecurrentPolicy
    mean: MeanBeliefPolicy | MeanRecurrentPolicy
    entropy: EntropyBeliefPolicy | EntropyRecurrentPolicy
    carry_and_log_prob: CarryAndLogProbRecurrentPolicy | None = None
    pathwise_log_prob: PathwiseLogProbRecurrentPolicy | None = None


class InitQCritic(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        obs_dim: int,
        design_dim: int,
        batch_size: int,
    ) -> Parameters:
        """Initialise Q-critic parameters with dummy inputs."""


class ResetQCritic(Protocol):
    def __call__(self, batch_size: int) -> Any:
        """Reset the recurrent carry state."""


class PathwiseQValues(Protocol):
    def __call__(
        self,
        params: Parameters,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Scan Q(h_t, xi_t) over a full episode.

        The encoder processes the history ``(o_t, designs[t])`` for
        ``t = 0 .. T-1``, and the decoder evaluates
        ``Q(h_t, designs[t+1])`` where ``designs[t+1] = xi_t``.

        Returns (T, N) Q-values.
        """


class PathwiseQHidden(Protocol):
    def __call__(
        self,
        params: Parameters,
        observations: Array,
        designs: Array,
    ) -> Array:
        r"""Run only the encoder, returning (num_steps, N, hidden_dim) hidden states."""


class EvaluateQDecoder(Protocol):
    def __call__(
        self,
        params: Parameters,
        hidden: Array,
        design: Array,
    ) -> Array:
        r"""Evaluate the Q decoder at a single step: Q(h, xi) -> (N,)."""


class QCritic(NamedTuple):
    r"""Recurrent Q-critic bundling init, reset, and pathwise scan callables."""

    init: InitQCritic
    reset: ResetQCritic
    pathwise_values: PathwiseQValues
    pathwise_hidden: PathwiseQHidden
    evaluate_decoder: EvaluateQDecoder


class SSMEnv(NamedTuple):
    r"""State-space model environment for Bayesian inference.

    Bundles the prior, likelihood, initial condition, and dimensions needed
    to run IBIS, SMC-based inference, and policy optimisation.

    Attributes:
        name: str
            Human-readable environment identifier.
        obs_dim: int
            Observation dimension.
        theta_dim: int
            Parameter dimension.
        design_dim: int
            Design (action) dimension.
        horizon: int
            Number of experimental steps T.
        init_obs: Array
            Initial observation $x_0$.
        prior: Prior
            Prior distribution over $\theta$.
        likelihood: Likelihood
            Observation model $p(x_{t+1} \mid x_t, \xi_t, \theta)$.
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
    """Belief-augmented MDP environment for robust experimental design.

    Encapsulates the predictive dynamics, information-theoretic reward, and
    belief update so that the SMC code only deals with particle mechanics.

    Attributes:
        name: str
            Human-readable environment identifier.
        obs_dim: int
            Observation dimension.
        theta_dim: int
            Parameter dimension.
        design_dim: int
            Design (action) dimension.
        horizon: int
            Number of experimental steps T.
        init_obs: Array
            Initial observation $x_0$.
        init_belief: Callable
            (rng_key, num_particles) -> SMCBelief.
        update_belief: Callable
            (rng_key, belief, observations, designs, time_index) -> SMCBelief.
            Performs a single IBIS step: reweight, conditionally resample,
            and apply an MCMC move kernel when ESS drops below threshold.
        dynamics_fn: Callable
            (rng_key, belief, observation, design) -> next_observation.
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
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
    """Fully-observed MDP environment for control.

    Bundles the dynamics, reward, and initial condition needed to run
    SMC-based trajectory optimisation via score_climbing.

    Attributes:
        name: str
            Human-readable environment identifier.
        obs_dim: int
            Observation (state) dimension.
        design_dim: int
            Design (action) dimension.
        horizon: int
            Episode length T.
        init_obs: Array
            Initial observation $x_0$.
        dynamics_fn: Callable
            Transition function.
        reward_fn: Callable
            Reward function.
    """

    name: str
    obs_dim: int
    design_dim: int
    horizon: int
    init_obs: Array
    dynamics_fn: Callable
    reward_fn: Callable
