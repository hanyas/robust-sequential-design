"""J_alpha from ``execute_policy`` returns vs from ``smc_for_bamdp`` log-evidence."""

from __future__ import annotations

import jax.numpy as jnp
import pytest
from distrax import Block
from flax import nnx
from jax import Array
from jax import random
from jax.scipy.special import logsumexp

from robayesed.bamdp import execute_policy
from robayesed.bamdp import smc_for_bamdp
from robayesed.envs import create_linear_kalman_bamdp
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh

ALPHA = 1.65
RISK_PARAM = (ALPHA - 1.0) / ALPHA


def _build_policy(env, seed: int = 0) -> GaussPoolingPolicy:
    """A small fixed pooled-history policy usable by both rollout paths."""
    rngs = nnx.Rngs(seed)
    pooling_dim = 16
    return GaussPoolingPolicy(
        encoder=PoolingEncoder(
            PairTokenizer(env.obs_dim, env.design_dim),
            hidden_dim=(32,),
            pooling_dim=pooling_dim,
            rngs=rngs,
        ),
        decoder=MultiHeadGaussDecoder(
            input_dim=pooling_dim + env.obs_dim + env.design_dim,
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


@pytest.mark.parametrize("alpha", [0.5, ALPHA])
def test_smc_log_evidence_matches_return_logsumexp(alpha) -> None:
    """On its own trajectories, ``log_evidence / risk_param`` equals the old formula."""
    env = create_linear_kalman_bamdp()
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
            alpha=alpha,
            slew_rate=0.0,
            entropy_mult=0.0,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            ess_threshold=0.0,
            stochastic=stochastic,
        )
        returns = jnp.sum(history.rewards, axis=0)
        risk_param = (alpha - 1.0) / alpha
        j_returns = _jalpha_from_returns(returns, risk_param)
        j_evidence = log_evidence / risk_param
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
    env = create_linear_kalman_bamdp()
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
    env = create_linear_kalman_bamdp()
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
