"""Reward closures for MDP and BAMDP environments."""

from __future__ import annotations

from functools import partial

import distrax
import jax
import jax.numpy as jnp
from jax import Array

from rsed.inference.belief import nominal_kalman_belief
from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.types import BAMDPReward, GaussianLikelihood, KalmanBelief, Likelihood, MDPReward, SMCBelief


def info_gain_increment(
    belief: SMCBelief,
    log_likelihoods: Array,
) -> Array:
    r"""Compute the one-step information gain increment.

    Args:
        belief: SMCBelief
            Current belief, before incorporating the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        Array
            Scalar information gain increment $g_t$.
    """
    # Updated (unnormalized) log-weights and normalized weights
    updated_log_weights = belief.log_weights + log_likelihoods
    updated_weights = jax.nn.softmax(updated_log_weights)

    # E_{q_t}[log f_t]
    posterior_expectation = jnp.dot(updated_weights, log_likelihoods)

    # log E_{q_{t-1}}[f_t]
    log_marginal = jax.nn.logsumexp(updated_log_weights) - jax.nn.logsumexp(belief.log_weights)

    return posterior_expectation - log_marginal


def robust_info_gain_increment(
    alpha: float,
    belief: SMCBelief,
    log_likelihoods: Array,
) -> tuple[Array, Array]:
    r"""Compute the one-step robust information increment and log-potential.

    Args:
        alpha: float
            Robustness parameter in (0, 1).
        belief: SMCBelief
            Current alpha-tilted SMC belief, before incorporating
            the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        tuple[Array, Array]
            Log increment $g_t^\alpha$ and log potential $\log \Psi_t$.
    """
    log_nom_weights, _ = nominal_log_weights_from_alpha(belief, alpha)
    log_E_alpha_f_alpha = jax.nn.logsumexp(belief.log_weights + alpha * log_likelihoods)
    log_E_nom_f = jax.nn.logsumexp(log_nom_weights + log_likelihoods)

    log_increment = (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)
    log_potential = log_E_alpha_f_alpha / alpha - log_E_nom_f

    return log_increment, log_potential


def quadratic_reward(
    goal: Array,
    goal_cost: Array,
    design_cost: Array,
) -> MDPReward:
    r"""Negative quadratic tracking cost with design regularisation.

    Wraps the current state angle into $[0, 2\pi)$ before penalising
    deviation from ``goal``.
    """

    @partial(jnp.vectorize, signature="(o),(d)->()")
    def reward_fn(observation: Array, design: Array) -> Array:
        q, dq = observation
        x = jnp.array([q % (2.0 * jnp.pi), dq])
        goal_penalty = jnp.sum(goal_cost * jnp.square(x - goal))
        design_penalty = jnp.sum(design_cost * jnp.square(design))
        return -0.5 * (goal_penalty + design_penalty)

    return reward_fn


def robust_info_gain_reward(likelihood: Likelihood) -> BAMDPReward:
    r"""Robust one-step information-gain increment $g_t^\alpha$.

    Closes over ``likelihood`` only; ``alpha`` is supplied at call time
    so the same reward closure can be reused across robustness levels.
    """

    @partial(jax.vmap, in_axes=(0, None, 0, 0, 0))
    def reward_fn(
        next_observation: Array,
        alpha: float,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        log_liks = jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        log_increment, _ = robust_info_gain_increment(alpha, belief, log_liks)
        return log_increment

    return reward_fn


def kalman_info_gain_reward(
    likelihood: GaussianLikelihood,
    prior,
) -> BAMDPReward:
    r"""Closed-form robust one-step info-gain increment $g_t^\alpha$ for the
    linear-Gaussian case.

    Both expectations in
    $g_t^\alpha = \frac{1}{\alpha-1} \log \frac{\mathbb{E}_{b_t^\alpha}[f^\alpha]}
    {(\mathbb{E}_{b_t^{\text{nom}}}[f])^\alpha}$
    have closed forms when $b_t$ is Gaussian and $f$ is linear-Gaussian.
    The nominal posterior is recovered from the alpha-tilted belief via
    :func:`rsed.inference.belief.nominal_kalman_belief`.

    Requires $\alpha \neq 1$ (denominator carries a $1/(\alpha-1)$ factor).
    ``alpha`` is supplied at call time.

    Args:
        likelihood: GaussianLikelihood
            Linear-Gaussian likelihood exposing ``statistics(obs, design)``.
        prior
            Gaussian prior with ``mean`` and ``cov`` attributes.
    """

    @partial(jax.vmap, in_axes=(0, None, 0, 0, 0))
    def reward_fn(
        next_observation: Array,
        alpha: float,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        H, h, R = likelihood.statistics(observation, design)
        d = next_observation.shape[-1]

        nominal = nominal_kalman_belief(belief, prior, alpha)

        pred_mean_nom = H @ nominal.mean + h
        pred_cov_nom = R + H @ nominal.cov @ H.T
        log_pdf_nom = distrax.MultivariateNormalFullCovariance(
            loc=pred_mean_nom, covariance_matrix=pred_cov_nom
        ).log_prob(next_observation)

        pred_mean_alpha = H @ belief.mean + h
        pred_cov_alpha = R / alpha + H @ belief.cov @ H.T
        log_pdf_alpha = distrax.MultivariateNormalFullCovariance(
            loc=pred_mean_alpha, covariance_matrix=pred_cov_alpha
        ).log_prob(next_observation)

        # Constant from rewriting N(.; ., R)^alpha as a scaled N(.; ., R/alpha).
        log_C = (
            -(alpha - 1.0) * d / 2.0 * jnp.log(2.0 * jnp.pi)
            - (alpha - 1.0) / 2.0 * jnp.linalg.slogdet(R)[1]
            - d / 2.0 * jnp.log(alpha)
        )

        log_E_alpha_f_alpha = log_C + log_pdf_alpha
        log_E_nom_f = log_pdf_nom
        return (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)

    return reward_fn
