"""Generic BA-MDP RSAC rollout collection and training loop, shared by all state representations."""

from __future__ import annotations

from functools import partial
from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.bamdp._rsac_core import Representation
from rsed.bamdp._rsac_core import init_critic_state
from rsed.bamdp._rsac_core import init_entropy_state
from rsed.bamdp._rsac_core import init_policy_state
from rsed.bamdp._rsac_core import init_proposal_state
from rsed.bamdp._rsac_core import update_proposal
from rsed.bamdp._rsac_core import update_step
from rsed.critic import Critic
from rsed.policy import Policy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics
from rsed.types import Cache
from rsed.types import Rollout
from rsed.utils import prepend_tree


@partial(
    nnx.jit,
    static_argnames=(
        "reward_fn",
        "representation",
        "num_time_steps",
        "num_sim_envs",
        "stochastic",
    ),
)
def collect_rollout(
    rng_key: Array,
    policy: Policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    representation: Representation,
    *,
    alpha: float,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> Rollout:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Online policy sampling one design per step.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        representation: Representation
            State-representation strategy; supplies the policy's state
            view at every step.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        Rollout
            Batch-major episodes; ``beliefs`` carries the prior belief at
            entry ``0`` followed by the ``T`` post-update beliefs.
    """

    def loop_fn(carry, args):
        cache, belief, net_carry = carry
        key, time_index = args
        act_key, dynamics_key, belief_key = random.split(key, 3)

        next_carry, design = representation.act(
            rng_key=act_key,
            policy=policy,
            carry=net_carry,
            cache=cache,
            belief=belief,
            time_index=time_index,
            stochastic=stochastic,
        )

        observation = cache.observations[:, time_index]
        next_observation = dynamics.sample(
            rng_key=random.split(dynamics_key, num_sim_envs),
            alpha=alpha,
            belief=belief,
            observation=observation,
            design=design,
        )
        reward = reward_fn(
            alpha=alpha,
            next_observation=next_observation,
            belief=belief,
            observation=observation,
            design=design,
        )

        next_cache = Cache(
            observations=cache.observations.at[:, time_index + 1].set(next_observation),
            designs=cache.designs.at[:, time_index].set(design),
        )
        next_belief, _ = dynamics.update_belief(
            rng_key=random.split(belief_key, num_sim_envs),
            alpha=alpha,
            belief=belief,
            observations=next_cache.observations,
            designs=next_cache.designs,
            time_index=time_index + 1,
        )
        return (next_cache, next_belief, next_carry), (reward, next_belief)

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(dynamics.init_belief)(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))
    init_carry = representation.init_carry(policy, num_sim_envs)

    obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, dynamics.obs_dim)).at[:, 0].set(init_obs)
    design_cache = jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim))
    init_cache = Cache(observations=obs_cache, designs=design_cache)

    (cache, _, _), (rewards, beliefs) = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief, init_carry),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(num_time_steps, dtype=jnp.int32),
        ),
    )

    beliefs = prepend_tree(init_belief, beliefs)
    return Rollout(
        observations=cache.observations,
        designs=cache.designs,
        rewards=jnp.swapaxes(rewards, 0, 1),
        beliefs=jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), beliefs),
    )


def execute_policy(
    rng_key: Array,
    policy: Policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    representation: Representation,
    *,
    alpha: float,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout in the dict layout shared by all variants.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Online policy sampling one design per step.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        representation: Representation
            State-representation strategy.
        alpha: float
            Sibson robustness parameter.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Number of parallel simulation environments (``N``).
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        dict
            ``observations`` of shape ``(N, T+1, obs_dim)``,
            ``designs`` of shape ``(N, T, design_dim)`` where
            ``designs[:, t]`` is the design chosen at decision time
            ``t``, and ``rewards`` of shape ``(N, T)``.
    """
    rollout = collect_rollout(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        representation=representation,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
    return {
        "observations": rollout.observations,
        "designs": rollout.designs,
        "rewards": rollout.rewards,
    }


def train(
    rng_key: Array,
    policy: Policy,
    critics: Critic,
    targets: Critic,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    representation: Representation,
    *,
    alpha: float,
    discount: float = 0.99,
    entropy_init_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    window_length: int = 0,
    burn_in_length: int = 0,
    num_epochs: int,
    num_updates: int,
    batch_size: int,
    num_design_samples: int,
    policy_learning_rate: float = 3e-4,
    critic_learning_rate: float = 3e-4,
    polyak_learning_rate: float = 0.005,
    entropy_learning_rate: float | None = 3e-4,
    entropy_decay_rate: float = 0.0,
    max_gradient_norm: float | None = None,
    proposal_learning_rate: float = 3e-4,
    proposal_batch_size: int | None = None,
    callback: Callable | None = None,
) -> Policy:
    """Risk-sensitive SAC training loop on the BA-MDP.

    See ``rsed.bamdp.actor_critic`` for the argument reference; this loop
    is shared by all state representations.

    Returns:
        Policy
            The trained online policy.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_state = init_policy_state(policy, policy_learning_rate, max_gradient_norm)
    critic_state = init_critic_state(critics, targets, critic_learning_rate, max_gradient_norm)
    entropy_state = init_entropy_state(
        init_value=entropy_init_mult,
        learning_rate=entropy_learning_rate,
        design_dim=dynamics.design_dim,
        max_gradient_norm=max_gradient_norm,
    )
    proposal_state = init_proposal_state(dynamics, proposal_learning_rate, max_gradient_norm)
    proposal_batch = proposal_batch_size if proposal_batch_size is not None else batch_size

    buffer = representation.init_buffer(
        dynamics,
        num_time_steps=num_time_steps,
        capacity=max_buffer_size,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )
    buffer_state = buffer.init()

    def collect(key):
        return collect_rollout(
            rng_key=key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            representation=representation,
            alpha=alpha,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )

    while not bool(buffer.ready(buffer_state, min_buffer_size)):
        rng_key, rollout_key = random.split(rng_key)
        buffer_state = buffer.insert(buffer_state, collect(rollout_key))

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        rng_key, rollout_key = random.split(rng_key)
        rollout = collect(rollout_key)
        buffer_state = buffer.insert(buffer_state, rollout)

        if proposal_state is not None:
            rng_key, proposal_key = random.split(rng_key)
            update_proposal(proposal_key, proposal_state, rollout, batch_size=proposal_batch)

        for _ in range(num_updates):
            rng_key, sample_key, step_key = random.split(rng_key, 3)
            batch = representation.sample(buffer, buffer_state, sample_key, batch_size)
            update_step(
                rng_key=step_key,
                batch=batch,
                policy_state=policy_state,
                critic_state=critic_state,
                entropy_state=entropy_state,
                representation=representation,
                risk_param=risk_param,
                discount=discount,
                num_design_samples=num_design_samples,
                polyak_learning_rate=polyak_learning_rate,
            )

        if entropy_state.optimizer is not None:
            entropy_state = entropy_state._replace(target=entropy_state.target - entropy_decay_rate)

    if callback is not None:
        callback(num_epochs)

    return policy
