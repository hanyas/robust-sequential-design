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

import distrax
from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax
import pytest

from rsed.envs import SMCBeliefDynamics
from rsed.envs import create_pendulum_ssm
from rsed.inference import GaussPoolingProposal
from rsed.inference import FlowPoolingProposal
from rsed.inference import PoolingEncoder
from rsed.inference import TransitionTokenizer
from rsed.inference import create_learned_independence_kernel
from rsed.inference import create_learned_random_walk_kernel
from rsed.inference import create_random_walk_kernel
from rsed.inference import initialize_smc_belief
from rsed.inference import log_path_likelihood
from rsed.inference import make_cov_proposal
from rsed.inference import pretrain_flow_pooling_proposal
from rsed.inference import pretrain_gauss_pooling_proposal
from rsed.inference import train_flow_pooling_proposal
from rsed.inference import systematic_resampling
from rsed.inference import train_gauss_pooling_proposal
from rsed.inference import train_gauss_pooling_step
from rsed.inference.types import TrainableKernel
from rsed.policy import UniformRecurrentPolicy
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.utils import load_module_state
from rsed.utils import save_module_state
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
) -> GaussPoolingProposal:
    rngs = nnx.Rngs(seed)
    encoder = PoolingEncoder(
        tokenizer=TransitionTokenizer(obs_dim=likelihood.obs_dim, design_dim=likelihood.design_dim),
        hidden_dim=(32,),
        pooling_dim=16,
        rngs=rngs,
    )
    loc = jnp.zeros(likelihood.param_dim) if step_model else prior.mean
    return GaussPoolingProposal(
        encoder=encoder,
        hidden_dim=(32,),
        param_dim=likelihood.param_dim,
        loc=loc,
        scale=jnp.sqrt(jnp.diag(prior.cov)),
        bijector=bijector,
        full_covariance=full_covariance,
        rngs=rngs,
    )


def _make_flow_proposal(
    likelihood: Likelihood,
    prior: Prior,
    seed: int = 0,
    bijector=None,
) -> FlowPoolingProposal:
    rngs = nnx.Rngs(seed)
    encoder = PoolingEncoder(
        tokenizer=TransitionTokenizer(obs_dim=likelihood.obs_dim, design_dim=likelihood.design_dim),
        hidden_dim=(32,),
        pooling_dim=16,
        rngs=rngs,
    )
    return FlowPoolingProposal(
        encoder=encoder,
        hidden_dim=(32,),
        param_dim=likelihood.param_dim,
        loc=prior.mean,
        scale=jnp.sqrt(jnp.diag(prior.cov)),
        num_layers=2,
        conditioner_hidden=(32,),
        bijector=bijector,
        rngs=rngs,
    )


@pytest.mark.parametrize("full_covariance", [False, True])
def test_learned_kernel_preserves_tilted_target(full_covariance: bool) -> None:
    alpha = 0.5
    num_time_steps = 10

    ssm = create_pendulum_ssm()
    policy = UniformRecurrentPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    proposal = _make_proposal(
        ssm.likelihood,
        ssm.prior,
        full_covariance=full_covariance,
    )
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


def test_flow_learned_kernel_preserves_tilted_target() -> None:
    alpha = 0.5
    num_time_steps = 10

    ssm = create_pendulum_ssm()
    policy = UniformRecurrentPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    proposal = _make_flow_proposal(ssm.likelihood, ssm.prior)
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
    ibis_means = jnp.einsum("tn,tnd->td", ibis_history.weights, ibis_history.particles)

    assert jnp.allclose(
        ibis_means, kalman_means, atol=0.2
    ), f"Posterior means differ:\n  IBIS:   {ibis_means[-1]}\n  Kalman: {kalman_means[-1]}"


def test_learned_kernel_maintains_detilting_bookkeeping() -> None:
    alpha = 0.5
    num_time_steps = 4
    num_particles = 256

    ssm = create_pendulum_ssm()
    policy = UniformRecurrentPolicy(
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
    ssm = create_pendulum_ssm()
    proposal = _make_proposal(ssm.likelihood, ssm.prior)
    flow_proposal = _make_flow_proposal(ssm.likelihood, ssm.prior)
    step_proposal = _make_proposal(ssm.likelihood, ssm.prior, step_model=True)
    learned = create_learned_independence_kernel(proposal, num_moves=1)
    learned_flow = create_learned_independence_kernel(flow_proposal, num_moves=1)
    learned_rw = create_learned_random_walk_kernel(step_proposal, num_moves=1)
    static = create_random_walk_kernel(proposal_fn=make_cov_proposal(), num_moves=1)

    assert isinstance(learned, TrainableKernel)
    assert learned.module is proposal
    assert isinstance(learned_flow, TrainableKernel)
    assert learned_flow.module is flow_proposal
    assert isinstance(learned_rw, TrainableKernel)
    assert learned_rw.module is step_proposal
    assert not isinstance(static, TrainableKernel)


def test_learned_random_walk_kernel_rejects_bijector() -> None:
    ssm = create_pendulum_ssm()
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

    ssm = create_pendulum_ssm()
    policy = UniformRecurrentPolicy(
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

    ssm = create_pendulum_ssm()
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
        loss, grad_norm = train_gauss_pooling_step(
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

    ssm = create_pendulum_ssm()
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

    ssm = create_pendulum_ssm()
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

    particles = (
        ssm.prior.mean
        + 1.0
        + 0.3
        * random.normal(
            cloud_key,
            (num_rows, num_cloud_particles, ssm.likelihood.param_dim),
        )
    )
    weights = jnp.full((num_rows, num_cloud_particles), 1.0 / num_cloud_particles)

    losses = []
    for _ in range(50):
        loss, grad_norm = train_gauss_pooling_proposal(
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


def test_flow_weighted_mle_training_decreases_nll() -> None:
    num_rows = 64
    num_cloud_particles = 32
    num_time_steps = 5

    ssm = create_pendulum_ssm()
    proposal = _make_flow_proposal(ssm.likelihood, ssm.prior, seed=21)
    optimizer = nnx.Optimizer(
        proposal,
        optax.chain(optax.clip_by_global_norm(10.0), optax.adam(1e-2)),
        wrt=nnx.Param,
    )

    rng_key = random.PRNGKey(25)
    obs_key, design_key, cloud_key = random.split(rng_key, 3)
    observations = 0.1 * random.normal(obs_key, (num_rows, num_time_steps + 1, ssm.likelihood.obs_dim))
    designs = random.uniform(design_key, (num_rows, num_time_steps, ssm.likelihood.design_dim), minval=-1.0, maxval=1.0)
    masks = jnp.ones((num_rows, num_time_steps))

    particles = (
        ssm.prior.mean
        + 1.0
        + 0.3
        * random.normal(
            cloud_key,
            (num_rows, num_cloud_particles, ssm.likelihood.param_dim),
        )
    )
    weights = jnp.full((num_rows, num_cloud_particles), 1.0 / num_cloud_particles)

    losses = []
    for _ in range(50):
        loss, grad_norm = train_flow_pooling_proposal(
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


def test_pretraining_amortizes_the_posterior() -> None:
    num_time_steps = 8

    ssm = create_pendulum_ssm()
    proposal = _make_proposal(ssm.likelihood, ssm.prior, seed=3)

    losses = pretrain_gauss_pooling_proposal(
        rng_key=random.PRNGKey(7),
        proposal=proposal,
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        num_time_steps=num_time_steps,
        num_trajectories=2048,
        num_epochs=30,
        batch_size=32,
        learning_rate=1e-3,
    )
    assert losses[-1] < losses[0]

    policy = UniformRecurrentPolicy(
        low=jnp.array([-1.0]),
        high=jnp.array([1.0]),
    )
    init_obs = ssm.likelihood.init(random.PRNGKey(0))
    mask = jnp.ones((num_time_steps,))

    prior_errors, pretrained_errors = [], []
    for seed in range(5):
        _, observations, designs = _generate_trajectory(
            rng_key=random.PRNGKey(100 + seed),
            prior=ssm.prior,
            likelihood=ssm.likelihood,
            policy=policy,
            init_obs=init_obs,
            num_time_steps=num_time_steps,
        )
        kalman_mean = _run_kalman(ssm, observations, designs, alpha=1.0).mean[-1]
        predicted_mean = proposal.dist(
            jnp.vstack([init_obs[None], observations]),
            designs,
            mask,
        ).mean()
        pretrained_errors.append(jnp.sum((predicted_mean - kalman_mean) ** 2))
        prior_errors.append(jnp.sum((ssm.prior.mean - kalman_mean) ** 2))

    pretrained_error = jnp.mean(jnp.stack(pretrained_errors))
    prior_error = jnp.mean(jnp.stack(prior_errors))
    assert pretrained_error < 0.5 * prior_error, (
        "pre-training did not move the amortised posterior towards the "
        f"Kalman truth: {float(pretrained_error):.4f} vs prior "
        f"{float(prior_error):.4f}"
    )


def test_flow_pretraining_runs_on_prefix_objective() -> None:
    num_time_steps = 6

    ssm = create_pendulum_ssm()
    proposal = _make_flow_proposal(ssm.likelihood, ssm.prior, seed=23)

    losses = pretrain_flow_pooling_proposal(
        rng_key=random.PRNGKey(27),
        proposal=proposal,
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        num_time_steps=num_time_steps,
        num_trajectories=128,
        num_epochs=5,
        batch_size=16,
        learning_rate=1e-3,
    )
    assert losses.shape == (5,)
    assert jnp.all(jnp.isfinite(losses))


def test_flow_sample_and_log_prob_matches_log_prob() -> None:
    num_time_steps = 5

    ssm = create_pendulum_ssm()
    proposal = _make_flow_proposal(ssm.likelihood, ssm.prior, seed=31)
    rng_key = random.PRNGKey(33)
    observations = random.normal(rng_key, (num_time_steps + 1, ssm.likelihood.obs_dim))
    designs = random.uniform(random.fold_in(rng_key, 1), (num_time_steps, ssm.likelihood.design_dim), minval=-1.0, maxval=1.0)
    mask = jnp.ones((num_time_steps,))

    samples, sampled_log_probs = proposal.sample_and_log_prob(
        random.fold_in(rng_key, 2),
        16,
        observations,
        designs,
        mask,
    )
    rescored = proposal.log_prob(samples, observations, designs, mask)
    assert jnp.allclose(sampled_log_probs, rescored, atol=1e-5)


def test_module_state_round_trip(tmp_path) -> None:
    ssm = create_pendulum_ssm()
    source = _make_proposal(ssm.likelihood, ssm.prior, seed=11, full_covariance=True)
    target = _make_proposal(ssm.likelihood, ssm.prior, seed=12, full_covariance=True)

    input_key = random.PRNGKey(13)
    observations = random.normal(input_key, (5, ssm.likelihood.obs_dim))
    designs = random.normal(random.fold_in(input_key, 1), (4, ssm.likelihood.design_dim))
    mask = jnp.ones((4,))
    theta = ssm.prior.mean

    assert not jnp.allclose(
        source.log_prob(theta, observations, designs, mask),
        target.log_prob(theta, observations, designs, mask),
    )

    checkpoint = tmp_path / "proposal.pkl"
    save_module_state(checkpoint, source)
    load_module_state(checkpoint, target)

    assert jnp.allclose(
        source.log_prob(theta, observations, designs, mask),
        target.log_prob(theta, observations, designs, mask),
    )
