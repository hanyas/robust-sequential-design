"""V-free risk-sensitive soft actor-critic for the BA-MDP.

Twin-Q critics with Polyak-averaged targets; soft value computed implicitly.

Conventions
-----------
observations[t] = o_t            (t = 0 .. T)
designs[0]      = 0              (zero-pad; "previous design" at t = 0)
designs[t+1]    = xi_t           (design chosen at step t)
w               = eta_alpha * Q  = log W   (critic output, log-exponential scale)
u               = eta_alpha * V  = log U   (soft value,    log-exponential scale)
rho_t           = log Psi_t      (one-step robust log-potential from reward_fn)

eta_alpha = (alpha - 1) / alpha < 0  for alpha in (0, 1).
Because eta_alpha < 0, clipped double-Q uses **max** on the w scale
(= min on the raw Q scale).
"""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from jax import Array, random

from rsed.bamdp.collector import collect_episodes
from rsed.bamdp.replay import (
    Episode,
    ReplayBuffer,
    add_episodes,
    create_replay_buffer,
    sample_episodes,
)
from rsed.envs import BAMDP
from rsed.types import Parameters, Policy, PRNGKey, QCritic


# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------


class RSACState(NamedTuple):
    """Training state for risk-sensitive SAC.

    Attributes:
        actor: TrainState
            TrainState for the policy.
        q1: TrainState
            TrainState for Q-critic 1.
        q2: TrainState
            TrainState for Q-critic 2.
        q1_target_params: Parameters
            Polyak-averaged Q1 parameters.
        q2_target_params: Parameters
            Polyak-averaged Q2 parameters.
        step: Array
            Scalar training step counter.
    """

    actor: TrainState
    q1: TrainState
    q2: TrainState
    q1_target_params: Parameters
    q2_target_params: Parameters
    step: Array


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def polyak_update(
    params: Parameters,
    target_params: Parameters,
    tau: float,
) -> Parameters:
    """Soft update: target <- tau * params + (1 - tau) * target."""
    return jax.tree.map(
        lambda p, tp: tau * p + (1.0 - tau) * tp,
        params,
        target_params,
    )


def _precompute_policy_carries(
    policy: Policy,
    actor_params: Parameters,
    observations: Array,
    designs: Array,
    batch_size: int,
):
    """Scan the policy encoder to obtain carries at each time step.

    Returns a pytree where leaf[t] = the carry *before* processing step t.
    Scanning over T+1 input steps yields T+1 output carries.
    """
    init_carry = policy.reset(batch_size)
    dummy_action = jnp.zeros((batch_size, policy.dim))

    def advance(carry, args):
        obs_t, des_t = args
        next_carry, _ = policy.carry_and_log_prob(
            dummy_action,
            actor_params,
            carry,
            obs_t,
            des_t,
        )
        return next_carry, carry  # output carry BEFORE advancing

    _, carries = jax.lax.scan(advance, init_carry, (observations, designs))
    return carries  # pytree of (num_steps, N, cell_size) per GRU layer


def _soft_value_at_step(
    rng_key: PRNGKey,
    q1_critic: QCritic,
    q2_critic: QCritic,
    q1_params: Parameters,
    q2_params: Parameters,
    policy: Policy,
    actor_params: Parameters,
    q1_hidden: Array,
    q2_hidden: Array,
    policy_carry,
    obs: Array,
    des: Array,
    eta_alpha: float,
    num_action_samples: int,
) -> Array:
    """Compute soft value u(h) via K-sample Monte Carlo.

    u(h) = logsumexp_k( max(w1,w2)(h, xi_k) - eta * log pi(xi_k|h) ) - log K

    max on the w = eta*Q scale corresponds to min on Q when eta < 0.

    Returns shape (N,).
    """
    design_keys = random.split(rng_key, num_action_samples)

    def sample_one(key):
        _, design, log_prob, _ = policy.sample_and_log_prob(
            key,
            actor_params,
            policy_carry,
            obs,
            des,
        )
        return design, log_prob

    designs_k, log_probs_k = jax.vmap(sample_one)(design_keys)
    # designs_k: (K, N, design_dim), log_probs_k: (K, N)

    q1_vals = jax.vmap(lambda d: q1_critic.evaluate_decoder(q1_params, q1_hidden, d))(designs_k)
    q2_vals = jax.vmap(lambda d: q2_critic.evaluate_decoder(q2_params, q2_hidden, d))(designs_k)

    # eta_alpha < 0, so min on Q scale = max on w = eta*Q scale
    clipped_q = jnp.maximum(q1_vals, q2_vals)  # (K, N)
    exponents = clipped_q - eta_alpha * log_probs_k  # (K, N)
    u = jax.nn.logsumexp(exponents, axis=0) - jnp.log(num_action_samples)  # (N,)
    return u  # in eta*V scale


# ------------------------------------------------------------------
# Q-critic targets and loss
# ------------------------------------------------------------------


def compute_q_targets(
    q1_critic: QCritic,
    q2_critic: QCritic,
    q1_target_params: Parameters,
    q2_target_params: Parameters,
    policy: Policy,
    actor_params: Parameters,
    observations: Array,
    designs: Array,
    log_potentials: Array,
    rng_key: PRNGKey,
    eta_alpha: float,
    num_action_samples: int,
) -> Array:
    """Compute log-domain Q targets: y_t = rho_t + u_target(h_{t+1}), u_target(h_T) = 0.

    Here u = eta_alpha * V is the soft value on the log-exponential scale
    (i.e. log U where U = exp(eta_alpha * V)).  The returned targets are
    in the same w = log W scale as the critic output.

    Args:
        observations: Array
            (T+1, N, obs_dim).
        designs: Array
            (T+1, N, design_dim).
        log_potentials: Array
            (T, N) rho_t = log Psi_t.

    Returns:
        Array
            (T, N) log-domain Q targets.
    """
    T, B = log_potentials.shape

    # Precompute target Q hidden states at all T+1 steps
    q1_hiddens = q1_critic.pathwise_hidden(q1_target_params, observations, designs)
    q2_hiddens = q2_critic.pathwise_hidden(q2_target_params, observations, designs)

    # Precompute policy carries at all T+1 steps
    all_carries = _precompute_policy_carries(
        policy,
        actor_params,
        observations,
        designs,
        B,
    )

    if T > 1:
        step_keys = random.split(rng_key, T - 1)
        # Soft values at h_1 .. h_{T-1}  (indices 1..T-1 in the arrays)
        carry_slices = jax.tree.map(lambda x: x[1:T], all_carries)

        soft_vals = jax.vmap(
            lambda key, q1h, q2h, o, d, pc: _soft_value_at_step(
                key,
                q1_critic,
                q2_critic,
                q1_target_params,
                q2_target_params,
                policy,
                actor_params,
                q1h,
                q2h,
                pc,
                o,
                d,
                eta_alpha,
                num_action_samples,
            )
        )(
            step_keys,
            q1_hiddens[1:T],
            q2_hiddens[1:T],
            observations[1:T],
            designs[1:T],
            carry_slices,
        )  # (T-1, N)

        terminal = jnp.zeros((1, B))
        next_values = jnp.concatenate([soft_vals, terminal], axis=0)  # (T, N)
    else:
        next_values = jnp.zeros((T, B))

    return log_potentials + 0.99 * next_values


def q_loss_fn(
    q_params: Parameters,
    q_critic: QCritic,
    observations: Array,
    designs: Array,
    q_targets: Array,
) -> Array:
    """Exponential-scale MSE loss for one Q-critic.

    The critic outputs w = log W. The Bellman fixed point is
    W(h,xi) = E[exp(rho) U(h')], so the unbiased single-sample target
    is W_hat = exp(rho + u_target). Regressing w directly against
    rho + u_target would collapse log E[exp(X)] into E[X] (Jensen bias).

    Instead we regress on the W scale, stabilised as::

        L = mean( (exp(w - target) - 1)^2 )

    which equals mean( (W/W_hat - 1)^2 ) and is scale-invariant.

    Args:
        q_params: Parameters
            Parameters of one Q-critic.
        q_critic: QCritic
            The Q-critic module.
        observations: Array
            (T+1, N, obs_dim).
        designs: Array
            (T+1, N, design_dim).
        q_targets: Array
            (T, N) stop-gradiented log-domain targets (rho + u_target).

    Returns:
        Array
            Scalar loss.
    """
    w_pred = q_critic.pathwise_values(q_params, observations, designs)  # (T, N)
    delta = w_pred - q_targets
    safe_delta = jnp.clip(delta, -10.0, 10.0)
    return jnp.mean((jnp.exp(safe_delta) - 1.0) ** 2)


# ------------------------------------------------------------------
# Actor loss
# ------------------------------------------------------------------


def actor_loss_fn(
    actor_params: Parameters,
    policy: Policy,
    q1_critic: QCritic,
    q2_critic: QCritic,
    q1_params: Parameters,
    q2_params: Parameters,
    observations: Array,
    designs: Array,
    rng_key: PRNGKey,
    eta_alpha: float,
    num_action_samples: int,
) -> Array:
    """Actor loss: minimise -E_t[V(h_t)].

    Gradients flow through actor_params; Q params are stop-gradiented.

    Args:
        observations: Array
            (T+1, N, obs_dim).
        designs: Array
            (T+1, N, design_dim).

    Returns:
        Array
            Scalar loss.
    """
    T = observations.shape[0] - 1
    B = observations.shape[1]

    sg_q1 = jax.lax.stop_gradient(q1_params)
    sg_q2 = jax.lax.stop_gradient(q2_params)

    # Precompute Q hidden states (no gradient needed)
    q1_hiddens = q1_critic.pathwise_hidden(sg_q1, observations, designs)
    q2_hiddens = q2_critic.pathwise_hidden(sg_q2, observations, designs)

    # Policy carries with gradient through actor_params
    all_carries = _precompute_policy_carries(
        policy,
        actor_params,
        observations,
        designs,
        B,
    )

    step_keys = random.split(rng_key, T)
    carry_slices = jax.tree.map(lambda x: x[:T], all_carries)

    def compute_v(key, q1h, q2h, o, d, pc):
        u = _soft_value_at_step(
            key,
            q1_critic,
            q2_critic,
            sg_q1,
            sg_q2,
            policy,
            actor_params,
            q1h,
            q2h,
            pc,
            o,
            d,
            eta_alpha,
            num_action_samples,
        )
        return u / eta_alpha  # V = u / eta

    soft_vals = jax.vmap(compute_v)(
        step_keys,
        q1_hiddens[:T],
        q2_hiddens[:T],
        observations[:T],
        designs[:T],
        carry_slices,
    )  # (T, N)

    return -jnp.mean(soft_vals)


# ------------------------------------------------------------------
# Single update step
# ------------------------------------------------------------------


@partial(
    jax.jit,
    static_argnames=(
        "policy",
        "q1_critic",
        "q2_critic",
        "num_action_samples",
    ),
)
def rsac_update_step(
    rng_key: PRNGKey,
    state: RSACState,
    batch: Episode,
    policy: Policy,
    q1_critic: QCritic,
    q2_critic: QCritic,
    eta_alpha: float,
    tau: float,
    num_action_samples: int,
) -> tuple[RSACState, dict]:
    """Single RSAC gradient step on a batch of episodes.

    Steps:
      1. Compute Q targets from target Qs + current policy
      2. Update Q1, Q2 via MSE
      3. Update actor via soft-value maximisation
      4. Polyak-update target Q networks

    Args:
        batch: Episode
            Episode batch with shapes (N, T+1, ...) and (N, T, ...).

    Returns:
        tuple[RSACState, dict]
            Updated RSACState and metrics dict.
    """
    # Transpose to time-major: (N, T+1, d) -> (T+1, N, d) etc.
    observations = jnp.swapaxes(batch.observations, 0, 1)
    designs = jnp.swapaxes(batch.designs, 0, 1)
    log_potentials = jnp.swapaxes(batch.log_potentials, 0, 1)  # (T, N)

    # --- Step 1: Q targets (all stop-gradiented) ---
    rng_key, sub_key = random.split(rng_key)
    q_targets = jax.lax.stop_gradient(
        compute_q_targets(
            q1_critic,
            q2_critic,
            state.q1_target_params,
            state.q2_target_params,
            policy,
            state.actor.params,
            observations,
            designs,
            log_potentials,
            sub_key,
            eta_alpha,
            num_action_samples,
        )
    )

    # --- Step 2: Update Q critics ---
    q1_loss, q1_grads = jax.value_and_grad(q_loss_fn)(
        state.q1.params,
        q1_critic,
        observations,
        designs,
        q_targets,
    )
    q2_loss, q2_grads = jax.value_and_grad(q_loss_fn)(
        state.q2.params,
        q2_critic,
        observations,
        designs,
        q_targets,
    )
    new_q1 = state.q1.apply_gradients(grads=q1_grads)
    new_q2 = state.q2.apply_gradients(grads=q2_grads)

    # --- Step 3: Update actor ---
    rng_key, sub_key = random.split(rng_key)
    a_loss, a_grads = jax.value_and_grad(actor_loss_fn)(
        state.actor.params,
        policy,
        q1_critic,
        q2_critic,
        new_q1.params,
        new_q2.params,
        observations,
        designs,
        sub_key,
        eta_alpha,
        num_action_samples,
    )
    new_actor = state.actor.apply_gradients(grads=a_grads)

    # --- Step 4: Polyak-update target Q ---
    new_q1_target = polyak_update(new_q1.params, state.q1_target_params, tau)
    new_q2_target = polyak_update(new_q2.params, state.q2_target_params, tau)

    new_state = RSACState(
        actor=new_actor,
        q1=new_q1,
        q2=new_q2,
        q1_target_params=new_q1_target,
        q2_target_params=new_q2_target,
        step=state.step + 1,
    )

    metrics = {
        "q1_loss": q1_loss,
        "q2_loss": q2_loss,
        "actor_loss": a_loss,
        "avg_reward": jnp.mean(jnp.sum(log_potentials, axis=0)),
    }
    return new_state, metrics


# ------------------------------------------------------------------
# Full training loop
# ------------------------------------------------------------------


def rsac_train(
    rng_key: PRNGKey,
    env: BAMDP,
    policy: Policy,
    q1_critic: QCritic,
    q2_critic: QCritic,
    alpha: float,
    num_epochs: int,
    episodes_per_epoch: int,
    num_belief_particles: int,
    replay_buffer_size: int,
    batch_size: int,
    num_gradient_steps: int,
    num_action_samples: int,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    tau: float = 0.005,
    callback: Callable | None = None,
) -> RSACState:
    """Full RSAC training loop.

    Each epoch:
      1. Collect episodes using the current policy.
      2. Add to replay buffer.
      3. Run ``num_gradient_steps`` gradient updates.

    Args:
        rng_key: PRNGKey
            Random key.
        env: BAMDP
            BAMDP environment.
        policy: Policy
            Recurrent design policy.
        q1_critic: QCritic
            First Q-critic module.
        q2_critic: QCritic
            Second Q-critic module.
        alpha: float
            Robustness parameter in (0, 1].
        num_epochs: int
            Number of collect-then-train iterations.
        episodes_per_epoch: int
            Episodes collected per epoch.
        num_belief_particles: int
            Inner belief particles M.
        replay_buffer_size: int
            Maximum buffer capacity.
        batch_size: int
            Mini-batch size for gradient updates.
        num_gradient_steps: int
            Gradient steps per epoch.
        num_action_samples: int
            K for soft-value Monte Carlo.
        actor_lr: float
            Learning rate for the actor.
        critic_lr: float
            Learning rate for the critics.
        tau: float
            Polyak averaging coefficient.
        callback: Callable | None
            Optional fn(epoch, metrics_dict).

    Returns:
        RSACState
            Final training state.
    """
    eta_alpha = (alpha - 1.0) / alpha

    # Initialise networks
    rng_key, k1, k2, k3 = random.split(rng_key, 4)
    actor_params = policy.init(k1, env.obs_dim, env.design_dim, batch_size)
    q1_params = q1_critic.init(k2, env.obs_dim, env.design_dim, batch_size)
    q2_params = q2_critic.init(k3, env.obs_dim, env.design_dim, batch_size)

    actor_tx = optax.adam(actor_lr)
    critic_tx = optax.adam(critic_lr)

    state = RSACState(
        actor=TrainState.create(
            params=actor_params,
            apply_fn=lambda *_: None,
            tx=actor_tx,
        ),
        q1=TrainState.create(
            params=q1_params,
            apply_fn=lambda *_: None,
            tx=critic_tx,
        ),
        q2=TrainState.create(
            params=q2_params,
            apply_fn=lambda *_: None,
            tx=critic_tx,
        ),
        q1_target_params=q1_params,
        q2_target_params=q2_params,
        step=jnp.int32(0),
    )

    buffer = create_replay_buffer(
        replay_buffer_size,
        env.horizon,
        env.obs_dim,
        env.design_dim,
    )

    for epoch in range(num_epochs):
        # --- Collect ---
        rng_key, sub_key = random.split(rng_key)
        new_episodes = collect_episodes(
            sub_key,
            env,
            policy,
            state.actor.params,
            episodes_per_epoch,
            num_belief_particles,
            alpha,
        )
        buffer = add_episodes(buffer, new_episodes, replay_buffer_size)

        # --- Train ---
        metrics = {}
        if buffer.size >= batch_size:
            for _ in range(num_gradient_steps):
                rng_key, k1, k2 = random.split(rng_key, 3)
                batch = sample_episodes(k1, buffer, batch_size)
                state, metrics = rsac_update_step(
                    k2,
                    state,
                    batch,
                    policy,
                    q1_critic,
                    q2_critic,
                    eta_alpha,
                    tau,
                    num_action_samples,
                )

        if callback is not None:
            callback(epoch, metrics)

    return state
