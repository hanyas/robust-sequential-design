"""Learned independence-MH proposal: invariance, threading, and training.

Four guarantees, each with a failure mode it guards:

1. Target preservation for arbitrary proposal parameters — the Hastings
   correction, not proposal quality, pins the alpha-tilted posterior, so
   IBIS with a randomly initialised proposal must still match the
   conjugate Kalman filter.
2. De-tilting bookkeeping — accepted moves must leave ``log_prior`` and
   ``cumulative_loglik`` consistent with the moved particles, or the
   nominal-belief reweighting downstream silently corrupts.
3. Liveness through jit — the kernel presents its live parameters as
   pytree data at every jit boundary, so an in-place optimiser update
   must change jitted results for the *same* dynamics object, without a
   rebuild and without retracing; regression for the staleness trap of
   storing the module (or a fixed snapshot) in static aux.
4. The weighted-MLE surrogate actually fits: training reduces the
   weighted negative log-likelihood of clouds under the proposal.

The learned kernel must satisfy the ``TrainableKernel`` protocol (and
static kernels must not), since score climbing keys its kernel M-step
on that check.
"""

from __future__ import annotations

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax
import pytest

import distrax

from rsed.envs import SMCBeliefDynamics
from rsed.envs import create_pendulum_ssm
from rsed.inference import HistoryGaussProposal
from rsed.inference import PooledTransitionEncoder
from rsed.inference import create_learned_independence_kernel
from rsed.inference import create_learned_random_walk_kernel
from rsed.inference import create_random_walk_kernel
from rsed.inference import initialize_smc_belief
from rsed.inference import log_path_likelihood
from rsed.inference import make_cov_proposal
from rsed.inference import systematic_resampling
from rsed.inference import train_history_gauss_proposal
from rsed.inference import train_history_gauss_step
from rsed.policy import RecurrentHistoryUniformPolicy
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.inference.types import TrainableKernel

from tests.test_independence_kernel import _generate_trajectory
from tests.test_independence_kernel import _run_ibis
from tests.test_independence_kernel import _run_kalman


def _make_proposal(
    likelihood: Likelihood,
    prior: Prior,
    seed: int = 0,
    full_covariance: bool = False,
    step_model: bool = False,
    bijector=None,
) -> HistoryGaussProposal:
    rngs = nnx.Rngs(seed)
    encoder = PooledTransitionEncoder(
        obs_dim=likelihood.obs_dim,
        design_dim=likelihood.design_dim,
        hidden_dim=(32,),
        pooling_dim=16,
        rngs=rngs,
    )
    loc = jnp.zeros(likelihood.param_dim) if step_model else prior.mean
    return HistoryGaussProposal(
        encoder=encoder,
        hidden_dim=(32,),
        param_dim=likelihood.param_dim,
        loc=loc,
        scale=jnp.sqrt(jnp.diag(prior.cov)),
        bijector=bijector,
        full_covariance=full_covariance,
        rngs=rngs,
    )


@pytest.mark.parametrize("full_covariance", [False, True])
def test_learned_kernel_preserves_tilted_target(full_covariance: bool) -> None:
    alpha = 0.5
    num_time_steps = 10

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    policy = RecurrentHistoryUniformPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    proposal = _make_proposal(ssm.likelihood, ssm.prior, full_covariance=full_covariance)
    kernel = create_learned_independence_kernel(proposal, num_moves=5)

    _, observations, designs = _generate_trajectory(
        rng_key=random.PRNGKey(0),
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        policy=policy,
        init_obs=ssm.likelihood.init(random.PRNGKey(0)),
        num_time_steps=num_time_steps,
    )

    kalman_history = _run_kalman(ssm, observations, designs, alpha=alpha)
    ibis_history = _run_ibis(
        ssm,
        observations,
        designs,
        num_time_steps=num_time_steps,
        kernel=kernel,
        alpha=alpha,
    )

    kalman_means = kalman_history.mean
    kalman_vars = jax.vmap(jnp.diag)(kalman_history.cov)

    ibis_means = jnp.einsum("tn,tnd->td", ibis_history.weights, ibis_history.particles)
    ibis_vars = jnp.einsum(
        "tn,tnd->td",
        ibis_history.weights,
        (ibis_history.particles - ibis_means[:, None, :]) ** 2,
    )

    assert jnp.allclose(
        ibis_means, kalman_means, atol=0.15
    ), f"Posterior means differ:\n  IBIS:   {ibis_means[-1]}\n  Kalman: {kalman_means[-1]}"
    assert jnp.allclose(
        ibis_vars, kalman_vars, atol=0.05
    ), f"Posterior variances differ:\n  IBIS:   {ibis_vars[-1]}\n  Kalman: {kalman_vars[-1]}"


def test_learned_kernel_maintains_detilting_bookkeeping() -> None:
    alpha = 0.5
    num_time_steps = 4
    num_particles = 256

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    policy = RecurrentHistoryUniformPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    proposal = _make_proposal(ssm.likelihood, ssm.prior)
    kernel = create_learned_independence_kernel(proposal, num_moves=3)

    _, observations, designs = _generate_trajectory(
        rng_key=random.PRNGKey(2),
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        policy=policy,
        init_obs=ssm.likelihood.init(random.PRNGKey(0)),
        num_time_steps=num_time_steps,
    )
    all_observations = jnp.vstack([ssm.likelihood.init(random.PRNGKey(0))[None], observations])

    belief = initialize_smc_belief(random.PRNGKey(3), ssm.prior, num_particles)
    time_index = num_time_steps

    path_loglik = jax.vmap(
        lambda theta: log_path_likelihood(
            likelihood=ssm.likelihood,
            theta=theta,
            observations=all_observations,
            designs=designs,
            time_index=time_index,
        )
    )
    belief = belief._replace(cumulative_loglik=path_loglik(belief.particles))

    moved, acceptance = kernel.apply(
        rng_key=random.PRNGKey(4),
        alpha=alpha,
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        belief=belief,
        observations=all_observations,
        designs=designs,
        time_index=time_index,
    )

    assert acceptance > 0.0
    assert not jnp.allclose(moved.particles, belief.particles)
    assert jnp.allclose(
        moved.log_prior,
        jax.vmap(ssm.prior.log_prob)(moved.particles),
        atol=1e-4,
    )
    assert jnp.allclose(moved.cumulative_loglik, path_loglik(moved.particles), atol=1e-4)


def test_kernel_satisfies_trainable_protocol() -> None:
    ssm = create_pendulum_ssm(num_time_steps=4)
    proposal = _make_proposal(ssm.likelihood, ssm.prior)
    step_proposal = _make_proposal(ssm.likelihood, ssm.prior, step_model=True)
    learned = create_learned_independence_kernel(proposal, num_moves=1)
    learned_rw = create_learned_random_walk_kernel(step_proposal, num_moves=1)
    static = create_random_walk_kernel(proposal_fn=make_cov_proposal(), num_moves=1)

    assert isinstance(learned, TrainableKernel)
    assert learned.module is proposal
    assert isinstance(learned_rw, TrainableKernel)
    assert learned_rw.module is step_proposal
    assert not isinstance(static, TrainableKernel)


def test_learned_random_walk_kernel_rejects_bijector() -> None:
    ssm = create_pendulum_ssm(num_time_steps=4)
    proposal = _make_proposal(
        ssm.likelihood,
        ssm.prior,
        step_model=True,
        bijector=distrax.Block(distrax.Tanh(), ndims=1),
    )
    with pytest.raises(ValueError, match="bijector"):
        create_learned_random_walk_kernel(proposal, num_moves=1)


def test_learned_random_walk_kernel_preserves_tilted_target() -> None:
    alpha = 0.5
    num_time_steps = 10

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    policy = RecurrentHistoryUniformPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    step_proposal = _make_proposal(ssm.likelihood, ssm.prior, step_model=True)
    kernel = create_learned_random_walk_kernel(step_proposal, num_moves=5)

    _, observations, designs = _generate_trajectory(
        rng_key=random.PRNGKey(0),
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        policy=policy,
        init_obs=ssm.likelihood.init(random.PRNGKey(0)),
        num_time_steps=num_time_steps,
    )

    kalman_history = _run_kalman(ssm, observations, designs, alpha=alpha)
    ibis_history = _run_ibis(
        ssm,
        observations,
        designs,
        num_time_steps=num_time_steps,
        kernel=kernel,
        alpha=alpha,
    )

    kalman_means = kalman_history.mean
    kalman_vars = jax.vmap(jnp.diag)(kalman_history.cov)

    ibis_means = jnp.einsum("tn,tnd->td", ibis_history.weights, ibis_history.particles)
    ibis_vars = jnp.einsum(
        "tn,tnd->td",
        ibis_history.weights,
        (ibis_history.particles - ibis_means[:, None, :]) ** 2,
    )

    assert jnp.allclose(
        ibis_means, kalman_means, atol=0.15
    ), f"Posterior means differ:\n  IBIS:   {ibis_means[-1]}\n  Kalman: {kalman_means[-1]}"
    assert jnp.allclose(
        ibis_vars, kalman_vars, atol=0.05
    ), f"Posterior variances differ:\n  IBIS:   {ibis_vars[-1]}\n  Kalman: {kalman_vars[-1]}"


def test_random_walk_pair_training_decreases_nll() -> None:
    num_rows = 64
    num_cloud_particles = 32
    num_time_steps = 5

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    step_proposal = _make_proposal(ssm.likelihood, ssm.prior, seed=2, step_model=True)
    kernel = create_learned_random_walk_kernel(step_proposal, num_moves=1)
    optimizer = nnx.Optimizer(
        kernel.module,
        optax.chain(optax.clip_by_global_norm(10.0), optax.adam(1e-2)),
        wrt=nnx.Param,
    )

    rng_key = random.PRNGKey(6)
    obs_key, design_key, cloud_key, center_key = random.split(rng_key, 4)
    observations = 0.1 * random.normal(obs_key, (num_rows, num_time_steps + 1, ssm.likelihood.obs_dim))
    designs = random.uniform(design_key, (num_rows, num_time_steps, ssm.likelihood.design_dim), minval=-1.0, maxval=1.0)
    masks = jnp.ones((num_rows, num_time_steps))

    # Clouds much wider than the init step scale, so the pair fit must
    # grow the step distribution to reduce the loss.
    centers = ssm.prior.mean + random.normal(center_key, (num_rows, 1, ssm.likelihood.param_dim))
    particles = centers + 1.0 * random.normal(
        cloud_key,
        (num_rows, num_cloud_particles, ssm.likelihood.param_dim),
    )
    weights = jnp.full((num_rows, num_cloud_particles), 1.0 / num_cloud_particles)

    losses = []
    for _ in range(50):
        loss, grad_norm = train_history_gauss_step(
            proposal=kernel.module,
            optimizer=optimizer,
            particles=particles,
            weights=weights,
            observations=observations,
            designs=designs,
            masks=masks,
        )
        losses.append(float(loss))
        assert jnp.isfinite(grad_norm)

    assert losses[-1] < losses[0]


def test_parameter_updates_reach_jitted_sweep_without_retrace() -> None:
    num_time_steps = 4

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    proposal = _make_proposal(ssm.likelihood, ssm.prior)
    dynamics = SMCBeliefDynamics(
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        kernel=create_learned_independence_kernel(proposal, num_moves=1),
        ess_threshold=0.75,
        resample_fn=systematic_resampling,
        num_particles=32,
    )

    observations = jnp.zeros((num_time_steps + 1, ssm.likelihood.obs_dim))
    designs = jnp.zeros((num_time_steps, ssm.likelihood.design_dim))
    mask = jnp.ones((num_time_steps,))
    theta = ssm.prior.mean

    traces = []

    @jax.jit
    def probe(dyn: SMCBeliefDynamics) -> Array:
        traces.append(None)
        module = nnx.merge(dyn.kernel.graphdef, dyn.kernel.state)
        return module.log_prob(theta, observations, designs, mask)

    before = probe(dynamics)

    optimizer = nnx.Optimizer(proposal, optax.sgd(0.1), wrt=nnx.Param)
    grads = nnx.grad(lambda p: -p.log_prob(theta, observations, designs, mask))(proposal)
    optimizer.update(proposal, grads)

    after = probe(dynamics)

    # The in-place update must reach the jitted region through the *same*
    # dynamics object — no rebuild, no refresh: the density changes (SGD
    # ascends it) and the second call reuses the first trace instead of
    # recompiling. Both fail if the kernel carries a fixed snapshot or
    # bakes its state in as a static constant.
    assert after > before
    assert len(traces) == 1


@pytest.mark.parametrize("full_covariance", [False, True])
def test_weighted_mle_training_decreases_nll(full_covariance: bool) -> None:
    num_rows = 64
    num_cloud_particles = 32
    num_time_steps = 5

    ssm = create_pendulum_ssm(num_time_steps=num_time_steps)
    proposal = _make_proposal(ssm.likelihood, ssm.prior, seed=1, full_covariance=full_covariance)
    optimizer = nnx.Optimizer(
        proposal,
        optax.chain(optax.clip_by_global_norm(10.0), optax.adam(1e-2)),
        wrt=nnx.Param,
    )

    rng_key = random.PRNGKey(5)
    obs_key, design_key, cloud_key = random.split(rng_key, 3)
    observations = 0.1 * random.normal(obs_key, (num_rows, num_time_steps + 1, ssm.likelihood.obs_dim))
    designs = random.uniform(design_key, (num_rows, num_time_steps, ssm.likelihood.design_dim), minval=-1.0, maxval=1.0)
    masks = jnp.ones((num_rows, num_time_steps))

    particles = ssm.prior.mean + 1.0 + 0.3 * random.normal(
        cloud_key,
        (num_rows, num_cloud_particles, ssm.likelihood.param_dim),
    )
    weights = jnp.full((num_rows, num_cloud_particles), 1.0 / num_cloud_particles)

    losses = []
    for _ in range(50):
        loss, grad_norm = train_history_gauss_proposal(
            proposal=proposal,
            optimizer=optimizer,
            particles=particles,
            weights=weights,
            observations=observations,
            designs=designs,
            masks=masks,
        )
        losses.append(float(loss))
        assert jnp.isfinite(grad_norm)

    assert losses[-1] < losses[0]
