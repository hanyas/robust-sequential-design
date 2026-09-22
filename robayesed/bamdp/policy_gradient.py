"""Policy gradient for the BA-MDP: nested-SMC E-step and policy-gradient M-step on the twisted path measure."""

from __future__ import annotations

import warnings
from typing import Callable

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array
from jax import random

from robayesed.bamdp._smc_core import backward_tracing
from robayesed.bamdp._smc_core import smc_for_bamdp
from robayesed.inference.imh import LearnedIndependentKernel
from robayesed.inference.rwmh import LearnedRandomWalkKernel
from robayesed.inference.tilting import nominal_log_weights_from_alpha
from robayesed.inference.types import TrainableKernel
from robayesed.inference.weights import systematic_resampling
from robayesed.policy.belief import GaussSetPolicy
from robayesed.policy.belief import train_gauss_set_policy
from robayesed.policy.pooling import GaussPoolingPolicy
from robayesed.policy.pooling import train_gauss_pooling_policy
from robayesed.policy.recurrent import GaussRecurrentPolicy
from robayesed.policy.recurrent import train_gauss_recurrent_policy
from robayesed.proposal.training import train_independent_parameter_proposal
from robayesed.proposal.training import train_random_walk_parameter_proposal
from robayesed.types import BAMDPReward
from robayesed.types import BeliefDynamics
from robayesed.types import History
from robayesed.types import Particles
from robayesed.types import SMCBelief
from robayesed.utils import batch_data

_ALPHA_ONE_CLIP = 0.9995


@jax.jit
def flatten_belief_triples(
    traced_particles: Particles,
    traced_beliefs: SMCBelief,
) -> tuple[Array, Array, SMCBelief]:
    r"""Align and flatten per-step (belief, observation, design) triples.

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


@jax.jit
def flatten_kernel_rows(
    history: History,
    beliefs: SMCBelief,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Build filtering-time (history, tilted-cloud) rows for kernel training.

    Args:
        history: History
            Sweep output of ``smc_for_bamdp``, leading shape
            ``(T + 1, N, ...)``; ``ancestors[t]`` are the resampling
            indices applied at entry of step ``t``.
        beliefs: SMCBelief
            Time-major sweep beliefs, leading shape ``(T + 1, N, ...)``;
            entry ``t`` has absorbed ``t`` transitions.

    Returns:
        tuple[Array, Array, Array, Array, Array]
            ``(particles, weights, observations, designs, masks)`` with
            leading axis ``T * N``: belief particles ``(T * N, M,
            param_dim)`` and weights ``(T * N, M)``, observation caches
            ``(T * N, T + 1, obs_dim)``, design caches ``(T * N, T,
            design_dim)``, and transition masks ``(T * N, T)``.
    """
    observations = history.particles.observations
    designs = history.particles.designs
    num_steps = designs.shape[0] - 1
    num_particles = designs.shape[1]

    init_design_cache = jnp.zeros((num_particles, num_steps, designs.shape[-1]))
    init_obs_cache = jnp.zeros((num_particles, num_steps + 1, observations.shape[-1]))
    init_obs_cache = init_obs_cache.at[:, 0].set(observations[0])

    def replay(carry, args):
        obs_cache, design_cache = carry
        time_index, ancestor, obs, design = args
        obs_cache = obs_cache[ancestor].at[:, time_index].set(obs)
        design_cache = design_cache[ancestor].at[:, time_index - 1].set(design)
        return (obs_cache, design_cache), (obs_cache, design_cache)

    time_indices = jnp.arange(1, num_steps + 1, dtype=jnp.int32)
    _, (obs_caches, design_caches) = jax.lax.scan(
        f=replay,
        init=(init_obs_cache, init_design_cache),
        xs=(time_indices, history.ancestors[1:], observations[1:], designs[1:]),
    )

    flat_size = num_steps * num_particles
    flat_obs = obs_caches.reshape(flat_size, num_steps + 1, -1)
    flat_designs = design_caches.reshape(flat_size, num_steps, -1)
    flat_time = jnp.repeat(time_indices, num_particles)
    masks = (jnp.arange(num_steps) < flat_time[..., None]).astype(flat_designs.dtype)

    flat_beliefs = jax.tree.map(
        lambda x: x[1:].reshape(flat_size, *x.shape[2:]),
        beliefs,
    )
    return flat_beliefs.particles, flat_beliefs.weights, flat_obs, flat_designs, masks


def policy_gradient(
    rng_key: Array,
    policy: GaussRecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    slew_rate: float,
    entropy_mult: float = 0.0,
    num_time_steps: int,
    num_particles: int,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    num_epochs: int,
    policy_batch_size: int,
    policy_learning_rate: float = 3e-4,
    proposal_learning_rate: float = 3e-4,
    proposal_batch_size: int | None = None,
    max_gradient_norm: float = 10.0,
    evaluation_callback: Callable | None = None,
) -> GaussRecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy:
    r"""Policy-gradient loop for the BA-MDP (score-climbing / inclusive-KL M-step): alternate nested SMC (E) and policy gradient (M).

    Args:
        rng_key: Array
            Random key.
        policy: GaussRecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy
            Recurrent policy, updated in place.
        dynamics: BeliefDynamics
            Belief-conditioned transition object.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        alpha: float
            Information-objective robustness parameter. Exactly ``1`` is approximated by
            ``0.9995`` because the Feynman-Kac potentials degenerate to
            uniform at one.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$ inside the
            risk-sensitive utility.
        entropy_mult: float
            Utility entropy coefficient, matching RSAC: potentials contain
            ``risk_param * (reward - entropy_mult * log_prob)``. The M-step
            includes the associated score factor ``1 - risk_param * entropy_mult``.
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
        ess_threshold: float
            ESS threshold for resampling.
        resample_fn: Callable
            Resampling function.
        num_epochs: int
            Number of E-M iterations.
        policy_batch_size: int
            Mini-batch size for the policy M-step gradient updates.
        policy_learning_rate: float
            Adam learning rate for the policy M-step.
        proposal_learning_rate: float
            Adam learning rate for the proposal M-step; ignored unless
            ``dynamics.kernel`` is trainable.
        proposal_batch_size: int | None
            Mini-batch size for the proposal M-step; defaults to
            ``policy_batch_size``. Ignored unless ``dynamics.kernel`` is
            trainable.
        max_gradient_norm: float
            Global L2 gradient-norm clip applied before both M-steps'
            Adam updates.
        evaluation_callback: Callable | None
            Optional ``fn(epoch, diagnostics)`` called initially as
            ``fn(0, None)`` and after each completed epoch.

    Returns:
        GaussRecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy
            The updated policy module.
    """
    if alpha == 1.0:
        warnings.warn(
            f"policy_gradient received alpha == 1.0; clipping it to {_ALPHA_ONE_CLIP:g} "
            "because the Feynman-Kac potentials are degenerate at exactly one.",
            RuntimeWarning,
            stacklevel=2,
        )
        alpha = _ALPHA_ONE_CLIP

    optimizer = nnx.Optimizer(
        policy,
        optax.chain(
            optax.clip_by_global_norm(max_gradient_norm),
            optax.adam(policy_learning_rate),
        ),
        wrt=nnx.Param,
    )
    risk_param = (alpha - 1.0) / alpha
    # The tilted path density contains pi**(1 - eta * beta). Keep the
    # existing sign convention, including this policy-dependent score factor.
    sign = (1.0 if alpha > 1.0 else -1.0) * (1.0 - risk_param * entropy_mult)

    kernel = getattr(dynamics, "kernel", None)
    trainable_kernel = kernel if isinstance(kernel, TrainableKernel) else None
    kernel_optimizer: nnx.Optimizer | None = None
    train_kernel_fn: Callable | None = None
    kernel_batch_size = proposal_batch_size if proposal_batch_size is not None else policy_batch_size

    if trainable_kernel is not None:
        kernel_optimizer = nnx.Optimizer(
            trainable_kernel.module,
            optax.chain(
                optax.clip_by_global_norm(max_gradient_norm),
                optax.adam(proposal_learning_rate),
            ),
            wrt=nnx.Param,
        )
        if isinstance(trainable_kernel, LearnedRandomWalkKernel):
            train_kernel_fn = train_random_walk_parameter_proposal
        elif isinstance(trainable_kernel, LearnedIndependentKernel):
            train_kernel_fn = train_independent_parameter_proposal
        else:
            raise ValueError(
                f"no training routine for kernel {trainable_kernel.name!r}; add a "
                "train_... function and dispatch it here."
            )

    if evaluation_callback is not None:
        evaluation_callback(0, None)

    for epoch in range(num_epochs):

        rng_key, sub_key = random.split(rng_key)
        history, beliefs, _, history_info, belief_info = smc_for_bamdp(
            rng_key=sub_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            slew_rate=slew_rate,
            entropy_mult=entropy_mult,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=True,
        )

        rng_key, sub_key = random.split(rng_key)
        (
            traced_particles,
            traced_beliefs,
            traced_indices,
        ) = backward_tracing(
            rng_key=sub_key,
            history=history,
            beliefs=beliefs,
            resample_fn=resample_fn,
        )

        losses: list[Array] = []
        grad_norms: list[Array] = []

        if isinstance(policy, GaussSetPolicy):
            if not isinstance(traced_beliefs, SMCBelief):
                raise TypeError("GaussSetPolicy requires particle-based beliefs")
            (
                flat_designs,
                flat_observations,
                flat_beliefs,
            ) = flatten_belief_triples(
                traced_particles=traced_particles,
                traced_beliefs=traced_beliefs,
            )
            num_triples = flat_designs.shape[0]
            nominal_weights = None
            # Belief tokenizers use a second weight channel for the nominal posterior.
            if policy.encoder.tokenizer.num_weights > 1:
                _, nominal_weights = nominal_log_weights_from_alpha(
                    flat_beliefs, alpha, objective=getattr(dynamics, "objective", "sibson")
                )

            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, policy_batch_size)
            for batch_idx in batch_indices:
                batch_beliefs = jax.tree.map(lambda x: x[batch_idx, ...], flat_beliefs)
                batch_designs = jax.tree.map(lambda x: x[batch_idx, ...], flat_designs)
                batch_observations = jax.tree.map(lambda x: x[batch_idx, ...], flat_observations)
                loss, grad_norm = train_gauss_set_policy(
                    policy=policy,
                    optimizer=optimizer,
                    designs=batch_designs,
                    beliefs=batch_beliefs,
                    observations=batch_observations,
                    sign=sign,
                    nominal_weights=None if nominal_weights is None else nominal_weights[batch_idx],
                )
                losses.append(loss)
                grad_norms.append(grad_norm)
        elif isinstance(policy, GaussPoolingPolicy):
            flat_obs, flat_designs, flat_time, flat_targets = flatten_pooled_triples(
                traced_particles=traced_particles,
            )
            num_triples = flat_targets.shape[0]
            flat_masks = (jnp.arange(flat_designs.shape[-2]) < (flat_time[..., None] - 1)).astype(flat_designs.dtype)

            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, policy_batch_size)
            for batch_idx in batch_indices:
                loss, grad_norm = train_gauss_pooling_policy(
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
            batch_indices = batch_data(sub_key, num_particles, policy_batch_size)
            for batch_idx in batch_indices:
                designs = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.designs)
                observations = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.observations)
                loss, grad_norm = train_gauss_recurrent_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=observations,
                    designs=designs,
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)

        kernel_losses: list[Array] = []
        kernel_grad_norms: list[Array] = []

        if trainable_kernel is not None:
            if train_kernel_fn is None or kernel_optimizer is None:
                raise RuntimeError("trainable kernel was not initialized")
            if not isinstance(beliefs, SMCBelief):
                raise TypeError("trainable kernels require particle-based beliefs")
            (
                kernel_particles,
                kernel_weights,
                kernel_observations,
                kernel_designs,
                kernel_masks,
            ) = flatten_kernel_rows(history=history, beliefs=beliefs)
            num_rows = kernel_weights.shape[0]
            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_rows, kernel_batch_size)
            for batch_idx in batch_indices:
                loss, grad_norm = train_kernel_fn(
                    proposal=trainable_kernel.module,
                    optimizer=kernel_optimizer,
                    particles=kernel_particles[batch_idx],
                    weights=kernel_weights[batch_idx],
                    observations=kernel_observations[batch_idx],
                    designs=kernel_designs[batch_idx],
                    masks=kernel_masks[batch_idx],
                )
                kernel_losses.append(loss)
                kernel_grad_norms.append(grad_norm)

        diagnostics = {
            "history_info": history_info,
            "belief_info": belief_info,
            "traced_indices": traced_indices,
            "losses": jnp.stack(losses) if losses else jnp.zeros((0,)),
            "grad_norms": jnp.stack(grad_norms) if grad_norms else jnp.zeros((0,)),
            "kernel_losses": jnp.stack(kernel_losses) if kernel_losses else jnp.zeros((0,)),
            "kernel_grad_norms": jnp.stack(kernel_grad_norms) if kernel_grad_norms else jnp.zeros((0,)),
        }
        if evaluation_callback is not None:
            evaluation_callback(epoch + 1, diagnostics)

    return policy
