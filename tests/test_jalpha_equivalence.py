"""J_alpha from ``execute_policy`` returns vs from ``smc_for_bamdp`` log-evidence.

The RSAC eval callbacks used to estimate the risk-sensitive objective by rolling
out ``execute_policy`` and forming, from the per-episode returns ``R``,

    J_alpha = (logsumexp(risk_param * R) - log N) / risk_param.

They now read ``log_evidence`` straight out of ``smc_for_bamdp`` and set

    J_alpha = log_evidence / risk_param.

Both rollout paths draw the next observation from the same alpha-tilted
belief-predictive ``dynamics.sample`` and score it with the same ``reward_fn``.
``smc_for_bamdp`` adds history log-weights, optional resampling, a slew penalty
and an entropy bonus on top. Under the eval settings the callbacks actually use
-- ``slew_rate=0``, ``ess_threshold=0`` (history resampling disabled) and no
entropy term -- the per-step log-evidence increment is
``logsumexp(W + risk_param * r) - logsumexp(W)``, and with the weights never
resampled these telescope to ``logsumexp(risk_param * R) - log N``. So the two
J_alpha expressions are the *same* estimator, not merely two estimators of the
same quantity.

``test_smc_log_evidence_matches_return_logsumexp`` pins the exact identity down
on shared trajectories; ``test_execute_policy_and_smc_agree_on_jalpha`` checks
the two full pipelines land on the same value up to Monte-Carlo noise.
"""

from __future__ import annotations

from distrax import Block
from flax import nnx
from jax import Array
from jax import random
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from robayesed.bamdp import execute_policy
from robayesed.bamdp import smc_for_bamdp
from robayesed.envs import create_pendulum_kalman_bamdp
from robayesed.policy import GaussRecurrentPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import RecurrentEncoder
from robayesed.policy import Tanh

ALPHA = 1.65
RISK_PARAM = (ALPHA - 1.0) / ALPHA


def _build_policy(env, seed: int = 0) -> GaussRecurrentPolicy:
    """A small fixed recurrent policy usable by both rollout paths."""
    rngs = nnx.Rngs(seed)
    cell_dim = (16,)
    return GaussRecurrentPolicy(
        encoder=RecurrentEncoder(
            obs_dim=env.obs_dim,
            design_dim=env.design_dim,
            hidden_dim=(32,),
            cell_dim=cell_dim,
            rngs=rngs,
        ),
        decoder=MultiHeadGaussDecoder(
            input_dim=cell_dim[-1],
            hidden_dim=(32,),
            output_dim=env.design_dim,
            init_log_std=0.0,
            min_log_std=-5.0,
            max_log_std=2.0,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )


def _jalpha_from_returns(returns: Array, risk_param: float) -> Array:
    """The old ``execute_policy`` estimator: entropic risk of the returns."""
    num_particles = returns.shape[0]
    return (logsumexp(risk_param * returns) - jnp.log(num_particles)) / risk_param


def test_smc_log_evidence_matches_return_logsumexp() -> None:
    """On its own trajectories, ``log_evidence / risk_param`` equals the old formula."""
    env = create_pendulum_kalman_bamdp()
    policy = _build_policy(env)
    num_time_steps, num_particles = 12, 512

    # Holds whether or not the policy is sampled, as long as the entropy term is
    # off: the deterministic mean (stochastic=False) and a sampled design
    # (stochastic=True, entropy_mult=0) both give log_w_inc = risk_param * reward.
    for stochastic in (False, True):
        history, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=random.PRNGKey(0),
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            alpha=ALPHA,
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            ess_threshold=0.0,
            stochastic=stochastic,
        )
        returns = jnp.sum(history.rewards, axis=0)
        j_returns = _jalpha_from_returns(returns, RISK_PARAM)
        j_evidence = log_evidence / RISK_PARAM
        assert jnp.allclose(j_returns, j_evidence, atol=1e-3, rtol=1e-4), (
            f"stochastic={stochastic}: "
            f"J from returns {float(j_returns):.6f} != "
            f"J from log-evidence {float(j_evidence):.6f}"
        )


def test_entropy_term_breaks_the_identity() -> None:
    """Guard: with an entropy bonus the log-evidence is no longer the returns' risk.

    Documents why the callback passes ``stochastic=False`` (equivalently
    ``entropy_mult=0``): a non-zero entropy term folds ``log_probs`` into the
    log-weight increment, so ``log_evidence`` stops being a function of the
    rewards alone.
    """
    env = create_pendulum_kalman_bamdp()
    policy = _build_policy(env)
    num_time_steps, num_particles = 12, 512

    history, _, log_evidence, _, _ = smc_for_bamdp(
        rng_key=random.PRNGKey(0),
        policy=policy,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        alpha=ALPHA,
        slew_rate=0.0,
        entropy_mult=0.5,
        num_time_steps=num_time_steps,
        num_particles=num_particles,
        ess_threshold=0.0,
        stochastic=True,
    )
    returns = jnp.sum(history.rewards, axis=0)
    j_returns = _jalpha_from_returns(returns, RISK_PARAM)
    j_evidence = log_evidence / RISK_PARAM
    assert not jnp.allclose(j_returns, j_evidence, atol=1e-2)


def test_execute_policy_and_smc_agree_on_jalpha() -> None:
    """The two full pipelines estimate the same J_alpha up to Monte-Carlo noise."""
    env = create_pendulum_kalman_bamdp()
    policy = _build_policy(env)
    num_time_steps, num_particles = 10, 4096
    num_seeds = 6

    j_execute = []
    j_smc = []
    for seed in range(num_seeds):
        results = execute_policy(
            rng_key=random.PRNGKey(seed),
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            alpha=ALPHA,
            num_time_steps=num_time_steps,
            num_sim_envs=num_particles,
            stochastic=False,
        )
        returns = jnp.sum(results["rewards"], axis=1)
        j_execute.append(_jalpha_from_returns(returns, RISK_PARAM))

        _, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=random.PRNGKey(1000 + seed),
            policy=policy,
            dynamics=env.dynamics,
            reward_fn=env.reward_fn,
            alpha=ALPHA,
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            ess_threshold=0.0,
            stochastic=False,
        )
        j_smc.append(log_evidence / RISK_PARAM)

    j_execute = jnp.stack(j_execute)
    j_smc = jnp.stack(j_smc)
    assert jnp.all(jnp.isfinite(j_execute)) and jnp.all(jnp.isfinite(j_smc))
    # Same estimator, independent draws at matched N: the seed-averaged values
    # agree within a few Monte-Carlo standard errors.
    assert jnp.abs(jnp.mean(j_execute) - jnp.mean(j_smc)) < 0.05, (
        f"execute_policy J_alpha={float(jnp.mean(j_execute)):.4f} vs "
        f"smc_for_bamdp J_alpha={float(jnp.mean(j_smc)):.4f}"
    )
