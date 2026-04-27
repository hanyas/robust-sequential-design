"""
SMC-based trajectory sampling for the BA-MDP formulation of robust
sequential experimental design.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array, random
from optax import losses

from rsed.inference.types import Cache, History, Particles
from rsed.inference.utils import effective_sample_size, normalize_log_weights, systematic_resampling
from rsed.policy import train_gauss_belief_policy, train_gauss_recurrent_policy
from rsed.policy.belief import BeliefGaussPolicy
from rsed.policy.types import RecurrentPolicy
from rsed.policy.utils import batch_data, flatten_decision_triples
from rsed.types import BAMDPReward, Belief, BeliefDynamics, PRNGKey, SMCBelief
from rsed.utils import append_tree, prepend_tree, tree_take


def resample_history(
    rng_key: PRNGKey,
    history: History,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> History:
    """Adaptively resample history particles when ESS drops below threshold.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current history particle cloud.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS fraction to trigger resampling. Setting this to ``0.0`` disables
            outer resampling entirely.

    Returns:
        History
            Resampled history with ancestor indices recorded.
    """
    num_particles = history.log_weights.shape[0]
    ess = effective_sample_size(history.log_weights)
    should_resample = ess < ess_threshold * num_particles

    def do_resample(current: History) -> History:
        indices = resample_fn(rng_key, current.weights)
        return current._replace(
            particles=tree_take(current.particles, indices),
            log_weights=jnp.full((num_particles,), -jnp.log(num_particles)),
            weights=jnp.ones(num_particles) / num_particles,
            ancestors=indices,
        )

    def no_resample(current: History) -> History:
        indices = jnp.arange(num_particles, dtype=jnp.int32)
        return current._replace(ancestors=indices)

    return jax.lax.cond(should_resample, do_resample, no_resample, history)


def smc_step(
    rng_key: PRNGKey,
    history: History,
    belief: SMCBelief,
    cache: Cache,
    alpha: float,
    policy: RecurrentPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float,
    ess_threshold: float,
    resample_fn: Callable,
    stochastic: bool,
    time_index: int,
) -> tuple[History, Cache, Belief, Array]:
    """A single BA-MDP SMC step.

    Accumulates the per-step log-evidence contribution
    ``log Z_t - log Z_{t-1} = logsumexp(log_w + log_inc) - logsumexp(log_w)``
    using the standard Del Moral estimator. ``history.log_weights`` is
    normalised on entry (see ``smc_for_bamdp`` / ``resample_history``), so
    ``logsumexp(history.log_weights) == 0`` by invariant.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current history particle cloud.
        cache: Cache
            Accumulated observation/design history buffers.
        belief: SMCBelief
            Per-history-particle beliefs.
        dynamics: BeliefDynamics
            Belief-conditioned transition; ``dynamics.sample`` advances the
            state and ``dynamics.update_belief`` performs the IBIS step.
        policy: RecurrentPolicy
            Recurrent design policy.
        reward_fn: BAMDPReward
            ``reward_fn(next_obs, belief, obs, design) -> g_t^alpha``.
        alpha: float
            Robustness parameter in (0, 1). The per-step log-potential
            is ``log Psi_t = risk_param * g_t^alpha`` with
            ``risk_param = (alpha - 1) / alpha``.
        slew_rate: float
            Penalty on design changes.
        ess_threshold: float
            ESS threshold for history resampling. ``0.0`` disables resampling.
        resample_fn: Callable
            Resampling function for history particles.
        time_index: int
            Current time step (1-indexed for the kernel).
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean.

    Returns:
        tuple[History, Cache, SMCBelief, Array]
            Updated history, cache, belief, and the scalar log-evidence
            increment for this step.
    """
    risk_param = (alpha - 1.0) / alpha
    num_particles = history.log_weights.shape[0]

    rng_key, sub_key = random.split(rng_key)
    history = resample_history(
        rng_key=sub_key,
        history=history,
        resample_fn=resample_fn,
        ess_threshold=ess_threshold,
    )
    particles = history.particles
    ancestors = history.ancestors

    belief = tree_take(belief, ancestors)
    cache = Cache(
        observations=cache.observations[:, ancestors],
        designs=cache.designs[:, ancestors],
    )

    rng_key, sub_key = random.split(rng_key)
    if isinstance(policy, BeliefGaussPolicy):
        next_carry, design_sample, design_mean = policy.sample(
            rng_key=sub_key,
            belief=belief,
            observation=particles.observations,
        )
    else:
        next_carry, design_sample, design_mean = policy.sample(
            rng_key=sub_key,
            carry=particles.carry,
            observation=particles.observations,
            design=particles.designs,
        )
    designs = jax.lax.select(stochastic, design_sample, design_mean)

    rng_key, sub_key = random.split(rng_key)
    pred_keys = random.split(sub_key, num_particles)
    next_observations = dynamics.sample(
        pred_keys,
        alpha,
        belief,
        particles.observations,
        designs,
    )

    rewards = reward_fn(
        next_observations,
        alpha,
        belief,
        particles.observations,
        designs,
    )
    slew = jax.vmap(jnp.dot)(designs - particles.designs, designs - particles.designs)

    log_w_inc = risk_param * rewards - slew_rate * slew
    log_evidence_inc = jax.nn.logsumexp(history.log_weights + log_w_inc) - jax.nn.logsumexp(history.log_weights)
    next_log_weights, next_weights = normalize_log_weights(history.log_weights + log_w_inc)

    next_cache = Cache(
        observations=cache.observations.at[time_index].set(next_observations),
        designs=cache.designs.at[time_index - 1].set(designs),
    )

    rng_key, sub_key = random.split(rng_key)
    update_keys = random.split(sub_key, num_particles)

    per_particle_obs = jnp.transpose(next_cache.observations, (1, 0, 2))
    per_particle_designs = jnp.transpose(next_cache.designs, (1, 0, 2))

    next_belief = dynamics.update_belief(
        update_keys,
        alpha,
        belief,
        per_particle_obs,
        per_particle_designs,
        time_index,
    )
    next_particles = Particles(
        carry=next_carry,
        observations=next_observations,
        designs=designs,
    )
    next_history = History(
        particles=next_particles,
        log_weights=next_log_weights,
        weights=next_weights,
        ancestors=ancestors,
        rewards=rewards,
    )
    return next_history, next_cache, next_belief, log_evidence_inc


@partial(
    nnx.jit,
    static_argnames=(
        "num_time_steps",
        "num_particles",
        "reward_fn",
        "resample_fn",
        "stochastic",
    ),
)
def smc_for_bamdp(
    rng_key: PRNGKey,
    num_time_steps: int,
    num_particles: int,
    alpha: float,
    policy: RecurrentPolicy,
    init_obs: Array,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float = 0.0,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    stochastic: bool = True,
) -> tuple[History, Belief, Array]:
    """Run the nested SMC forward sweep for BA-MDP trajectory sampling.

    Returns a scalar log-evidence estimate ``log Z_T`` in addition to the
    particle history. Under the identity
    ``J_alpha = (1 / risk_param) * log E_{p_phi}[prod Psi_t]``, dividing
    ``log_evidence`` by ``risk_param = (alpha - 1) / alpha`` yields the BAMDP
    objective. Evaluate a deterministic policy by passing ``stochastic=False``,
    ``ess_threshold=0.0`` (to disable outer resampling), and ``slew_rate=0.0``.

    Args:
        rng_key: PRNGKey
            Random key.
        init_obs: Array
            Initial observation $x_0$.
        dynamics: BeliefDynamics
            Belief-conditioned transition object (``sample`` /
            ``init_belief`` / ``update_belief``).
        reward_fn: BAMDPReward
            ``reward_fn(next_obs, belief, obs, design) -> g_t^alpha``.
        alpha: float
            Robustness parameter in (0, 1).
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
        policy: RecurrentPolicy
            Recurrent design policy (frozen during the sweep).
        slew_rate: float
            Penalty on design changes.
        ess_threshold: float
            ESS threshold for history resampling. ``0.0`` disables resampling.
        resample_fn: Callable
            Resampling function for history particles.
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean.

    Returns:
        tuple[History, SMCBelief, Array]
            Time-major history (T+1, N, ...), decision-time beliefs
            (T, N, ...) at each step before the IBIS update, and a scalar
            log-evidence estimate.
    """
    design_dim = policy.dim
    obs_dim = init_obs.shape[-1]

    rng_key, sub_key = random.split(rng_key)
    belief_keys = random.split(sub_key, num_particles)
    init_belief = jax.vmap(dynamics.init_belief)(belief_keys)

    init_carry = policy.reset(num_particles)
    init_obs = jnp.broadcast_to(init_obs, (num_particles, *init_obs.shape))
    init_designs = jnp.zeros((num_particles, policy.dim))

    init_particles = Particles(
        carry=init_carry,
        observations=init_obs,
        designs=init_designs,
    )
    init_history = History(
        particles=init_particles,
        log_weights=jnp.full((num_particles,), -jnp.log(num_particles)),
        weights=jnp.ones(num_particles) / num_particles,
        ancestors=jnp.arange(num_particles, dtype=jnp.int32),
        rewards=jnp.zeros(num_particles),
    )

    design_cache = jnp.zeros((num_time_steps, num_particles, design_dim))
    observation_cache = jnp.zeros((num_time_steps + 1, num_particles, obs_dim))
    observation_cache = observation_cache.at[0].set(init_obs)
    init_cache = Cache(
        observations=observation_cache,
        designs=design_cache,
    )

    def smc_loop(carry, args):
        history, cache, belief = carry
        key, time_idx = args
        next_history, next_cache, next_belief, log_evidence_step = smc_step(
            rng_key=key,
            history=history,
            belief=belief,
            cache=cache,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=stochastic,
            time_index=time_idx,
        )
        return (next_history, next_cache, next_belief), (next_history, belief, log_evidence_step)

    keys = random.split(rng_key, num_time_steps)
    time_indices = jnp.arange(1, num_time_steps + 1, dtype=jnp.int32)

    (_, _, final_belief), (all_history, all_beliefs, log_evidence_steps) = jax.lax.scan(
        f=smc_loop,
        init=(init_history, init_cache, init_belief),
        xs=(keys, time_indices),
    )

    history = prepend_tree(init_history, all_history)
    beliefs = append_tree(all_beliefs, final_belief)
    log_evidence = jnp.sum(log_evidence_steps)
    return history, beliefs, log_evidence


@partial(nnx.jit, static_argnames=("resample", "resample_fn"))
def backward_tracing(
    rng_key: PRNGKey,
    history: History,
    beliefs: SMCBelief,
    resample: bool = True,
    resample_fn: Callable = systematic_resampling,
) -> tuple[Particles, SMCBelief]:
    """Genealogy tracking to recover smoothed trajectories and beliefs.

    Args:
        rng_key: PRNGKey
            Random key (used when resample=True).
        history: History
            Output of smc_for_bamdp (time-major), shape (T+1, N, ...).
        beliefs: SMCBelief
            Time-major beliefs from smc_for_bamdp, shape (T+1, N, ...).
        resample: bool
            If True, sample final particles proportional to weights.
        resample_fn: Callable
            Resampling function.

    Returns:
        tuple[Particles, SMCBelief]
            traced_particles (T+1, N, ...) and traced_beliefs (T, N, ...).
    """
    _, num_particles = history.weights.shape

    ancestor = jax.lax.select(
        pred=resample,
        on_true=resample_fn(rng_key, history.weights[-1]),
        on_false=jnp.arange(num_particles, dtype=jnp.int32),
    )

    last_particles = tree_take(
        jax.tree.map(lambda x: x[-1], history.particles),
        ancestor,
    )

    def tracing_fn(idx, args):
        particles, ancestors = args
        a = ancestors[idx]
        return a, (a, tree_take(particles, a))

    _, (traced_indices, traced_particles) = jax.lax.scan(
        f=tracing_fn,
        init=ancestor,
        xs=(
            jax.tree.map(lambda x: x[:-1], history.particles),
            history.ancestors[1:],
        ),
        reverse=True,
    )

    traced_particles = append_tree(traced_particles, last_particles)
    traced_beliefs = jax.vmap(tree_take, in_axes=(0, 0))(
        jax.tree.map(lambda x: x[:-1], beliefs),
        traced_indices,
    )

    return traced_particles, traced_beliefs


def score_climbing(
    rng_key: PRNGKey,
    num_time_steps: int,
    num_particles: int,
    alpha: float,
    policy: RecurrentPolicy,
    init_obs: Array,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float,
    num_epochs: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> RecurrentPolicy:
    r"""Score-climbing loop for the BA-MDP: alternate nested SMC (E) and policy gradient (M).

    The policy is mutated in place by the M-step updates; the same module is
    returned for convenience.

    Args:
        rng_key: PRNGKey
            Random key.
        init_obs: Array
            Initial observation $x_0$.
        dynamics: BeliefDynamics
            Belief-conditioned transition object.
        reward_fn: BAMDPReward
            ``reward_fn(next_obs, belief, obs, design) -> g_t^alpha``.
        alpha: float
            Robustness parameter in (0, 1).
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
        policy: RecurrentPolicy
            Recurrent policy, updated in place.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$.
        num_epochs: int
            Number of E-M iterations.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        learning_rate: float
            Adam learning rate used for the M-step.
        ess_threshold: float
            ESS threshold for resampling.
        resample_fn: Callable
            Resampling function.
        callback: Callable | None
            Optional fn(epoch) called each epoch.

    Returns:
        RecurrentPolicy
            The updated policy module.
    """
    optimizer = nnx.Optimizer(policy, optax.adamw(learning_rate), wrt=nnx.Param)
    sign = 1.0 if alpha > 1.0 else -1.0

    for epoch in range(num_epochs):

        if callback is not None:
            callback(epoch)

        rng_key, sub_key = random.split(rng_key)
        history, beliefs, _ = smc_for_bamdp(
            rng_key=sub_key,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            alpha=alpha,
            policy=policy,
            init_obs=init_obs,
            dynamics=dynamics,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=True,
        )

        rng_key, sub_key = random.split(rng_key)
        traced_particles, traced_beliefs = backward_tracing(
            rng_key=sub_key,
            history=history,
            beliefs=beliefs,
            resample_fn=resample_fn,
        )

        if isinstance(policy, BeliefGaussPolicy):
            flat_designs, flat_observations, flat_beliefs = flatten_decision_triples(
                traced_particles=traced_particles,
                traced_beliefs=traced_beliefs,
            )
            num_triples = flat_designs.shape[0]

            losses = []
            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, batch_size)
            for batch_idx in batch_indices:
                beliefs = jax.tree.map(lambda x: x[batch_idx, ...], flat_beliefs)
                designs = jax.tree.map(lambda x: x[batch_idx, ...], flat_designs)
                observations = jax.tree.map(lambda x: x[batch_idx, ...], flat_observations)
                loss = train_gauss_belief_policy(
                    policy=policy,
                    optimizer=optimizer,
                    designs=designs,
                    beliefs=beliefs,
                    observations=observations,
                    sign=sign,
                )
                losses.append(loss)
        else:
            losses = []
            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_particles, batch_size)
            for batch_idx in batch_indices:
                designs = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.designs)
                observations = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.observations)
                loss = train_gauss_recurrent_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=observations,
                    designs=designs,
                    sign=sign,
                )
                losses.append(loss)

    if callback is not None:
        callback(epoch)

    return policy
