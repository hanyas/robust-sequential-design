"""Reward closures for MDP and BAMDP environments."""

from __future__ import annotations

from functools import partial

import distrax
import jax
import jax.numpy as jnp
from jax import Array

from robayesed.inference.kalman import nominal_kalman_belief
from robayesed.inference.tilting import nominal_log_weights_from_alpha
from robayesed.objectives import Objective
from robayesed.objectives import validate_objective
from robayesed.types import BAMDPReward
from robayesed.types import GaussianLikelihood
from robayesed.types import KalmanBelief
from robayesed.types import Likelihood
from robayesed.types import MDPReward
from robayesed.types import Prior
from robayesed.types import SMCBelief


def quadratic_reward(
    goal: Array,
    goal_cost: Array,
    design_cost: Array,
) -> MDPReward:
    r"""Negative quadratic tracking cost with design regularisation.

    Args:
        goal: Array
            Target state, shape (obs_dim,).
        goal_cost: Array
            Per-dimension weights on the squared state deviation.
        design_cost: Array
            Per-dimension weights on the squared design magnitude.

    Returns:
        MDPReward
            ``reward_fn(observation, design) -> reward`` batched over the
            leading axis.
    """

    @partial(jax.vmap, in_axes=(0, 0))
    def _vmapped_fn(observation: Array, design: Array) -> Array:
        q, dq = observation
        x = jnp.array([q % (2.0 * jnp.pi), dq])
        goal_penalty = jnp.sum(goal_cost * jnp.square(x - goal))
        design_penalty = jnp.sum(design_cost * jnp.square(design))
        return -0.5 * (goal_penalty + design_penalty)

    def reward_fn(observation: Array, design: Array) -> Array:
        return _vmapped_fn(observation, design)

    return reward_fn


def expected_info_gain_increment(
    belief: SMCBelief,
    log_likelihoods: Array,
) -> Array:
    r"""Particle estimate of the risk-neutral information-gain increment.

    Args:
        belief: SMCBelief
            Current ordinary Bayesian belief, before incorporating the new
            observation.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        Array
            Posterior expectation of the log likelihood-to-predictive ratio.
            Its expectation over the posterior predictive is the conditional
            Shannon information gain.
    """
    log_E_nom_f = jax.nn.logsumexp(belief.log_weights + log_likelihoods)
    log_posterior_weights = belief.log_weights + log_likelihoods - log_E_nom_f
    posterior_weights = jnp.exp(log_posterior_weights)
    log_f_over_E_nom_f = jnp.where(
        posterior_weights > 0.0,
        log_likelihoods - log_E_nom_f,
        0.0,
    )
    return jnp.sum(posterior_weights * log_f_over_E_nom_f)


def robust_info_gain_increment(
    alpha: float,
    belief: SMCBelief,
    log_likelihoods: Array,
    *,
    objective: Objective = "sibson",
) -> tuple[Array, Array]:
    r"""Compute the one-step robust information increment and log-potential.

    Args:
        alpha: float
            Robustness parameter in (0, 1]. At one, uses the conditional KL
            gain, whose expected sum is Shannon information gain. After a
            nonempty history this is not the pathwise limit of the Renyi gain.
        belief: SMCBelief
            Current alpha-tilted SMC belief, before incorporating
            the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

        objective: Objective
            Must match the tilted belief initialization and dynamics.

    Returns:
        tuple[Array, Array]
            Log increment $g_t^\alpha$ and log potential $\log \Psi_t$.
    """

    def risk_neutral(_):
        log_increment = expected_info_gain_increment(
            belief=belief,
            log_likelihoods=log_likelihoods,
        )
        return log_increment, jnp.zeros_like(log_increment)

    def risk_sensitive(_):
        log_nom_weights, _ = nominal_log_weights_from_alpha(belief, alpha, objective)
        log_E_alpha_f_alpha = jax.nn.logsumexp(belief.log_weights + alpha * log_likelihoods)
        log_E_nom_f = jax.nn.logsumexp(log_nom_weights + log_likelihoods)

        log_increment = (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)
        log_potential = log_E_alpha_f_alpha / alpha - log_E_nom_f
        return log_increment, log_potential

    return jax.lax.cond(alpha == 1.0, risk_neutral, risk_sensitive, operand=None)


def robust_info_gain_reward(likelihood: Likelihood, *, objective: Objective = "sibson") -> BAMDPReward[SMCBelief]:
    r"""Robust one-step information-gain increment $g_t^\alpha$.

    Args:
        likelihood: Likelihood
            Observation likelihood evaluated per belief particle.

        objective: Objective
            Must match the tilted belief initialization and dynamics.

    Returns:
        BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``
            batched over the leading axis.
    """

    validate_objective(objective)

    @partial(jax.vmap, in_axes=(None, 0, 0, 0, 0))
    def _vmapped_fn(
        alpha: float,
        next_observation: Array,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        log_liks = jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        log_increment, _ = robust_info_gain_increment(alpha, belief, log_liks, objective=objective)
        return log_increment

    def reward_fn(
        alpha: float,
        next_observation: Array,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return _vmapped_fn(alpha, next_observation, belief, observation, design)

    return reward_fn


def kalman_robust_info_gain_increment(
    alpha: float,
    likelihood: GaussianLikelihood,
    prior: Prior,
    belief: KalmanBelief,
    next_observation: Array,
    observation: Array,
    design: Array,
    *,
    objective: Objective = "sibson",
) -> Array:
    r"""Closed-form robust one-step info-gain increment $g_t^\alpha$ for the linear-Gaussian case.

    Args:
        alpha: float
            Robustness parameter.
        likelihood: GaussianLikelihood
            Linear-Gaussian likelihood exposing
            ``statistics(observation, design) -> (H, h, R)``.
        prior: Prior
            Gaussian prior with ``mean`` and ``cov`` attributes.
        belief: KalmanBelief
            Alpha-tilted Gaussian posterior.
        next_observation: Array
            New observation $x_{t+1}$.
        observation: Array
            Previous observation $x_t$.
        design: Array
            Design $\xi_t$ applied at the current step.

        objective: Objective
            Must match the tilted belief initialization and dynamics.

    Returns:
        Array
            Scalar robust info-gain increment $g_t^\alpha$.
    """

    def risk_neutral(_):
        return kalman_expected_info_gain_increment(
            likelihood=likelihood,
            belief=belief,
            observation=observation,
            design=design,
        )

    def risk_sensitive(_):
        H, h, R = likelihood.statistics(observation, design)
        d = next_observation.shape[-1]

        nominal = nominal_kalman_belief(belief, prior, alpha, objective)

        # fmt: off
        pred_mean_nom = H @ nominal.mean + h
        pred_cov_nom = R + H @ nominal.cov @ H.T
        log_E_nom_f = distrax.MultivariateNormalFullCovariance(
            loc=pred_mean_nom, covariance_matrix=pred_cov_nom
        ).log_prob(next_observation)

        pred_mean_alpha = H @ belief.mean + h
        pred_cov_alpha = R / alpha + H @ belief.cov @ H.T
        log_pdf_alpha = distrax.MultivariateNormalFullCovariance(
            loc=pred_mean_alpha, covariance_matrix=pred_cov_alpha
        ).log_prob(next_observation)
        # fmt: on

        # Constant from rewriting N(.; ., R)^alpha as a scaled N(.; ., R/alpha).
        log_C = (
            -(alpha - 1.0) * d / 2.0 * jnp.log(2.0 * jnp.pi)
            - (alpha - 1.0) / 2.0 * jnp.linalg.slogdet(R)[1]
            - d / 2.0 * jnp.log(alpha)
        )
        log_E_alpha_f_alpha = log_C + log_pdf_alpha
        return (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)

    return jax.lax.cond(alpha == 1.0, risk_neutral, risk_sensitive, operand=None)


def kalman_robust_info_gain_reward(
    likelihood: GaussianLikelihood,
    prior: Prior,
    *,
    objective: Objective = "sibson",
) -> BAMDPReward[KalmanBelief]:
    r"""Robust closed-form one-step info-gain increment $g_t^\alpha$ for the linear-Gaussian case.

    Args:
        likelihood: GaussianLikelihood
            Linear-Gaussian likelihood exposing
            ``statistics(observation, design) -> (H, h, R)``.
        prior: Prior
            Gaussian prior with ``mean`` and ``cov`` attributes.

        objective: Objective
            Must match the tilted belief initialization and dynamics.

    Returns:
        BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``
            batched over the leading axis.
    """

    validate_objective(objective)

    @partial(jax.vmap, in_axes=(None, 0, 0, 0, 0))
    def _vmapped_fn(
        alpha: float,
        next_observation: Array,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return kalman_robust_info_gain_increment(
            alpha=alpha,
            likelihood=likelihood,
            prior=prior,
            belief=belief,
            next_observation=next_observation,
            observation=observation,
            design=design,
            objective=objective,
        )

    def reward_fn(
        alpha: float,
        next_observation: Array,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return _vmapped_fn(alpha, next_observation, belief, observation, design)

    return reward_fn


def kalman_expected_info_gain_increment(
    likelihood: GaussianLikelihood,
    belief: KalmanBelief,
    observation: Array,
    design: Array,
) -> Array:
    r"""Conditional Shannon information gain for a Gaussian belief.

    Args:
        likelihood: GaussianLikelihood
            Linear-Gaussian likelihood providing
            ``statistics(observation, design) -> (H, h, R)``.
        belief: KalmanBelief
            Current Gaussian posterior over the model parameters.
        observation: Array
            Current observation $x_t$.
        design: Array
            Design $\xi_t$ applied at the current step.

    Returns:
        Array
            Scalar conditional mutual information, equal to the reduction in
            Gaussian log-determinant uncertainty after the next observation.
    """
    H, _, R = likelihood.statistics(observation, design)
    predictive_covariance = R + H @ belief.cov @ H.T
    return 0.5 * (jnp.linalg.slogdet(predictive_covariance)[1] - jnp.linalg.slogdet(R)[1])


def kalman_expected_info_gain_reward(likelihood: GaussianLikelihood) -> BAMDPReward[KalmanBelief]:
    """Build the exact risk-neutral information-gain reward.

    Args:
        likelihood: GaussianLikelihood
            Linear-Gaussian likelihood providing the observation matrix and
            covariance through ``statistics()``.

    Returns:
        BAMDPReward
            Batched conditional Shannon information-gain reward. ``alpha`` and
            ``next_observation`` are accepted for BAMDP compatibility but are
            unused because the reward is determined by the current belief and
            design.
    """

    @partial(jax.vmap, in_axes=(0, 0, 0))
    def _vmapped_fn(
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return kalman_expected_info_gain_increment(
            likelihood=likelihood,
            belief=belief,
            observation=observation,
            design=design,
        )

    def reward_fn(
        alpha: float,
        next_observation: Array,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        del alpha, next_observation
        return _vmapped_fn(belief, observation, design)

    return reward_fn
