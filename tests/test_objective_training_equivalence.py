"""Compare Sibson and Arimoto through ten real RSAC epochs at alpha one."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from distrax import Block
from flax import nnx

from robayesed.arch import MLP
from robayesed.arch import PoolingEncoder
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import actor_critic
from robayesed.critic import CriticHead
from robayesed.critic import create_pooling_critic_ensemble
from robayesed.envs.factories import create_smc_bamdp
from robayesed.envs.priors import GaussianPrior
from robayesed.envs.types import SSM
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_iso_proposal
from robayesed.policy import GaussDecoder
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import Tanh
from robayesed.tokenizer import PairTokenizer


class ScalarLikelihood(NamedTuple):
    """Small synthetic experiment with a design-dependent observation mean."""

    obs_dim: int = 1
    design_dim: int = 1
    param_dim: int = 1

    def init(self, rng_key):
        return jnp.zeros(1)

    def sample(self, rng_key, theta, observation, design):
        return theta * design + jax.random.normal(rng_key, (1,))

    def log_prob(self, next_observation, theta, observation, design):
        return -0.5 * jnp.sum((next_observation - theta * design) ** 2) - 0.5 * jnp.log(2 * jnp.pi)


def snapshot(tree):
    """Copy leaves before the next optimizer step mutates their owners."""
    return {
        jax.tree_util.keystr(path): np.array(leaf, copy=True)
        for path, leaf in jax.tree_util.tree_leaves_with_path(tree)
    }


def test_alpha_one_training_matches_for_ten_epochs(monkeypatch):
    seed = 37
    policy_key, critic_key, training_key = jax.random.split(jax.random.PRNGKey(seed), 3)

    def encoder(rngs):
        return PoolingEncoder(PairTokenizer(1, 1), (8,), 4, rngs=rngs)

    rngs = nnx.Rngs(policy_key)
    initial_policy = GaussPoolingPolicy(
        encoder(rngs), GaussDecoder(6, (8,), 1, rngs=rngs), Block(Tanh(), ndims=1)
    )
    initial_critics = create_pooling_critic_ensemble(
        encoder, lambda rngs: CriticHead(MLP(7, (8,), 1, rngs=rngs)), num_heads=2, rngs=nnx.Rngs(critic_key)
    )
    env = create_smc_bamdp(
        SSM(ScalarLikelihood(), GaussianPrior(jnp.array([0.4]), jnp.array([[1.3]]))),
        kernel=create_random_walk_kernel(make_iso_proposal(0.2), num_moves=1),
        num_particles=32,
        # Force resample/move so objective-dependent MCMC targets are exercised.
        ess_threshold=1.1,
    )
    original_collect = _rsac_pooling.collect_rollout
    original_step = _rsac_pooling.training_step
    traces = {}
    trace = {}

    def collect(**kwargs):
        rollout = original_collect(**kwargs)
        trace["rollouts"].append(snapshot((kwargs["rng_key"], rollout)))
        return rollout

    def step(**kwargs):
        batch = snapshot((kwargs["rng_key"], kwargs["batch"]))
        metrics = original_step(**kwargs)
        policy, critic, entropy = (kwargs[name] for name in ("policy_state", "critic_state", "entropy_state"))
        trace["updates"].append(
            {
                "batch": batch,
                "metrics": snapshot(metrics),
                "actor": snapshot(nnx.state(policy.module)),
                "critic": snapshot(nnx.state(critic.module)),
                "target": snapshot(nnx.state(critic.target)),
                "actor_optimizer": snapshot(nnx.state(policy.optimizer)),
                "critic_optimizer": snapshot(nnx.state(critic.optimizer)),
                "entropy": snapshot(nnx.state(entropy.module)),
                "entropy_optimizer": snapshot(nnx.state(entropy.optimizer)),
            }
        )
        return metrics

    monkeypatch.setattr(_rsac_pooling, "collect_rollout", collect)
    monkeypatch.setattr(_rsac_pooling, "training_step", step)
    for objective in ("sibson", "arimoto"):
        trace = {"rollouts": [], "updates": [], "epochs": []}
        selected = env.with_objective(objective)
        actor_critic(
            training_key,
            nnx.clone(initial_policy),
            nnx.clone(initial_critics),
            nnx.clone(initial_critics),
            selected.dynamics,
            selected.reward_fn,
            alpha=1.0,
            discount=0.99,
            slew_rate=0.01,
            num_time_steps=3,
            num_sim_envs=4,
            max_buffer_size=16,
            min_buffer_size=4,
            num_learning_epochs=10,
            num_shared_updates=2,
            shared_batch_size=8,
            num_design_samples=4,
            policy_learning_rate=1e-4,
            critic_learning_rate=3e-4,
            entropy_init_mult=0.2,
            entropy_learning_rate=1e-4,
            entropy_decay_rate=0.0007,
            metrics_callback=lambda epoch, metrics: trace["epochs"].append((epoch, snapshot(metrics))),
        )
        assert len(trace["rollouts"]) == 11  # One warm-up rollout and ten learning epochs.
        assert len(trace["updates"]) == 20
        assert [epoch for epoch, _ in trace["epochs"]] == list(range(1, 11))
        # Equivalence must not pass merely because both runs skipped learning.
        for name, initial in (("actor", initial_policy), ("critic", initial_critics), ("target", initial_critics)):
            before = snapshot(nnx.state(initial))
            after = trace["updates"][-1][name]
            assert any(not np.array_equal(before[key], after[key]) for key in before), name
        assert any(
            not np.array_equal(trace["updates"][0]["entropy"][key], trace["updates"][-1]["entropy"][key])
            for key in trace["updates"][0]["entropy"]
        )
        for update in trace["updates"]:
            assert bool(update["metrics"]["['policy/updated']"])
        traces[objective] = trace

    sibson, arimoto = snapshot(traces["sibson"]), snapshot(traces["arimoto"])
    assert sibson.keys() == arimoto.keys()
    max_difference = 0.0
    for key, expected in sibson.items():
        actual = arimoto[key]
        assert np.isfinite(expected).all() and np.isfinite(actual).all(), key
        if np.issubdtype(expected.dtype, np.inexact):
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7, err_msg=key)
            max_difference = max(max_difference, float(np.max(np.abs(actual - expected))))
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    print(f"Seed {seed}, 10 epochs, 20 updates: maximum Sibson/Arimoto difference = {max_difference:g}")
