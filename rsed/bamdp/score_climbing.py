"""
Score climbing for the BA-MDP: nested-SMC E-step and policy-gradient
M-step on the twisted path measure.
"""

from __future__ import annotations

from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.bamdp._smc_core import backward_tracing
from rsed.bamdp._smc_core import smc_for_bamdp
from rsed.inference.weights import systematic_resampling
from rsed.policy import train_belief_gauss_policy
from rsed.policy import train_pooled_history_gauss_policy
from rsed.policy import train_recurrent_history_gauss_policy
from rsed.policy.belief import BeliefGaussPolicy
from rsed.policy.pooled import PooledHistoryGaussPolicy
from rsed.policy.types import RecurrentHistoryPolicy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics
from rsed.types import Particles
from rsed.types import SMCBelief
from rsed.utils import batch_data


@jax.jit
def flatten_belief_triples(
    traced_particles: Particles,
    traced_beliefs: SMCBelief,
) -> tuple[Array, Array, SMCBelief]:
    r"""Align and flatten per-step (belief, observation, design) triples.

    ``backward_tracing`` returns a ``Particles`` cloud of shape
    ``(T+1, N, ...)`` (with ``designs[0]`` a zero placeholder from the SMC
    initialisation and ``observations[T]`` the post-final observation) and a
    ``SMCBelief`` of shape ``(T, N, ...)``. The decision-time triple at step
    ``t`` is

    .. code-block::

        traced_beliefs[t]                — pre-decision belief
        traced_particles.observations[t] — observation seen at decision time
        traced_particles.designs[t + 1]  — design drawn under the above

    so the aligned arrays are obtained by dropping ``designs[0]`` and
    ``observations[T]``. This helper performs that alignment and reshapes the
    leading ``(T, N)`` axes into a single flat ``(T·N,)`` axis suitable for
    SGD over independent decision triples.

    Args:
        traced_particles: Particles
            Backward-traced particle history, leading shape ``(T+1, N, ...)``.
        traced_beliefs: SMCBelief
            Backward-traced beliefs, leading shape ``(T, N, ...)``.

    Returns:
        tuple[Array, Array, SMCBelief]
            ``(flat_designs, flat_observations, flat_beliefs)``, each with
            leading axis ``T * N``. ``flat_beliefs`` is a tree-mapped
            ``SMCBelief`` whose leaves preserve the trailing per-leaf shape.
    """
    aligned_designs = traced_particles.designs[1:]
    aligned_obs = traced_particles.observations[:-1]
    num_steps, num_particles = aligned_designs.shape[:2]
    flat_size = num_steps * num_particles

    flat_designs = aligned_designs.reshape(flat_size, -1)
    flat_obs = aligned_obs.reshape(flat_size, -1)
    flat_beliefs = jax.tree.map(
        lambda x: x.reshape(flat_size, *x.shape[2:]),
        traced_beliefs,
    )
    return flat_designs, flat_obs, flat_beliefs


@jax.jit
def flatten_pooled_triples(
    traced_particles: Particles,
) -> tuple[Array, Array, Array, Array]:
    r"""Build aligned ``(T * N)`` decision-triple arrays for set-policy training.

    For each ``(n, t)`` decision triple (with ``t`` 1-indexed in ``1..T``), the
    aligned row contains the trajectory's full observation/design cache, the
    1-indexed step, and the chosen design at that step. Trajectory data is
    materialised once per step (``T`` repeats per trajectory) so that every
    array shares a leading ``T * N`` axis indexable by a single batch slice.

    Triple ordering is row-major over ``(t, n)``: row ``t * N + n`` corresponds
    to step ``t + 1`` in trajectory ``n``.

    Args:
        traced_particles: Particles
            Backward-traced particle history, leading shape ``(T + 1, N, ...)``.

    Returns:
        tuple[Array, Array, Array, Array]
            ``(observations, designs, time_indices, targets)``:
                - ``observations``: ``(T * N, T + 1, obs_dim)`` cache per row.
                - ``designs``: ``(T * N, T, design_dim)`` cache per row.
                - ``time_indices``: ``(T * N,)`` 1-indexed step per row.
                - ``targets``: ``(T * N, design_dim)`` chosen design per row.
    """
    obs_per_traj = jnp.swapaxes(traced_particles.observations, 0, 1)
    designs_per_traj = jnp.swapaxes(traced_particles.designs[1:], 0, 1)
    num_particles, num_steps = designs_per_traj.shape[:2]
    flat_size = num_steps * num_particles

    observations = jnp.tile(obs_per_traj, (num_steps, 1, 1))
    designs = jnp.tile(designs_per_traj, (num_steps, 1, 1))
    time_indices = jnp.repeat(jnp.arange(1, num_steps + 1, dtype=jnp.int32), num_particles)
    targets = jnp.swapaxes(designs_per_traj, 0, 1).reshape(flat_size, -1)

    return observations, designs, time_indices, targets


def score_climbing(
    rng_key: Array,
    num_time_steps: int,
    num_particles: int,
    alpha: float,
    policy: RecurrentHistoryPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float,
    num_epochs: int,
    batch_size: int,
    entropy_mult: float = 0.0,
    learning_rate: float = 3e-4,
    grad_clip: float = 10.0,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> RecurrentHistoryPolicy:
    r"""Score-climbing loop for the BA-MDP: alternate nested SMC (E) and policy gradient (M).

    The policy is mutated in place by the M-step updates; the same module is
    returned for convenience.

    Args:
        rng_key: Array
            Random key.
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
        alpha: float
            Sibson robustness parameter. Must not equal 1, where the
            Feynman-Kac potentials degenerate to uniform.
        policy: RecurrentHistoryPolicy
            Recurrent policy, updated in place.
        dynamics: BeliefDynamics
            Belief-conditioned transition object.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$.
        num_epochs: int
            Number of E-M iterations.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        entropy_mult: float
            Per-step entropy bonus weight passed to the E-step SMC sweep.
        learning_rate: float
            Adam learning rate used for the M-step.
        grad_clip: float
            Global L2 gradient-norm clip applied before the Adam update.
        ess_threshold: float
            ESS threshold for resampling.
        resample_fn: Callable
            Resampling function.
        callback: Callable | None
            Optional fn(epoch) called each epoch.

    Returns:
        RecurrentHistoryPolicy
            The updated policy module.
    """
    if alpha == 1.0:
        raise ValueError(
            "score_climbing is degenerate at alpha == 1: the Feynman-Kac "
            "potentials are uniform, so the twisted path measure carries no "
            "design signal and the M-step sign flips into minimising the "
            "policy's own log-likelihood; choose alpha != 1."
        )

    optimizer = nnx.Optimizer(
        policy,
        optax.chain(
            optax.clip_by_global_norm(grad_clip),
            optax.adam(learning_rate),
        ),
        wrt=nnx.Param,
    )
    sign = 1.0 if alpha > 1.0 else -1.0

    if callback is not None:
        callback(0, None)

    for epoch in range(num_epochs):

        rng_key, sub_key = random.split(rng_key)
        history, beliefs, _, history_info, belief_info = smc_for_bamdp(
            rng_key=sub_key,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            entropy_mult=entropy_mult,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=True,
        )

        rng_key, sub_key = random.split(rng_key)
        traced_particles, traced_beliefs, traced_indices = backward_tracing(
            rng_key=sub_key,
            history=history,
            beliefs=beliefs,
            resample_fn=resample_fn,
        )

        losses: list[Array] = []
        grad_norms: list[Array] = []

        if isinstance(policy, BeliefGaussPolicy):
            flat_designs, flat_observations, flat_beliefs = flatten_belief_triples(
                traced_particles=traced_particles,
                traced_beliefs=traced_beliefs,
            )
            num_triples = flat_designs.shape[0]

            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, batch_size)
            for batch_idx in batch_indices:
                beliefs = jax.tree.map(lambda x: x[batch_idx, ...], flat_beliefs)
                designs = jax.tree.map(lambda x: x[batch_idx, ...], flat_designs)
                observations = jax.tree.map(lambda x: x[batch_idx, ...], flat_observations)
                loss, grad_norm = train_belief_gauss_policy(
                    policy=policy,
                    optimizer=optimizer,
                    designs=designs,
                    beliefs=beliefs,
                    observations=observations,
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)
        elif isinstance(policy, PooledHistoryGaussPolicy):
            flat_obs, flat_designs, flat_time, flat_targets = flatten_pooled_triples(
                traced_particles=traced_particles,
            )
            num_triples = flat_targets.shape[0]
            flat_masks = (jnp.arange(flat_designs.shape[-2]) < (flat_time[..., None] - 1)).astype(flat_designs.dtype)

            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, batch_size)
            for batch_idx in batch_indices:
                loss, grad_norm = train_pooled_history_gauss_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=flat_obs[batch_idx],
                    designs=flat_designs[batch_idx],
                    masks=flat_masks[batch_idx],
                    targets=flat_targets[batch_idx],
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)
        else:
            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_particles, batch_size)
            for batch_idx in batch_indices:
                designs = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.designs)
                observations = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.observations)
                loss, grad_norm = train_recurrent_history_gauss_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=observations,
                    designs=designs,
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)

        diagnostics = {
            "history_info": history_info,
            "belief_info": belief_info,
            "traced_indices": traced_indices,
            "losses": jnp.stack(losses) if losses else jnp.zeros((0,)),
            "grad_norms": jnp.stack(grad_norms) if grad_norms else jnp.zeros((0,)),
        }
        if callback is not None:
            callback(epoch + 1, diagnostics)

    return policy
