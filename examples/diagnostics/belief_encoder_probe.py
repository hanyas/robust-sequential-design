"""
Diagnostics for the belief-variant encoders on the location-finding BA-MDP.

Trains the belief-conditioned RSAC variant briefly, then reports two
numbers the author asked for before deciding on encoder changes:

1. How often the encoder sees uniform-weight (freshly rejuvenated)
   clouds vs genuinely weighted alpha-tilted clouds during rollouts —
   the alternation is controlled by the filter's ``ess_threshold``.
2. How sensitive the trained policy / critic encoders are to a
   synthetic resample-move: the same posterior before and after
   rejuvenation, reported as embedding, design-mean, and Q drift.
   A noise floor (two independent rejuvenations compared to each
   other) calibrates what part of the drift is Monte-Carlo noise
   rather than representation switching.
"""

import argparse

from distrax import Block
from flax import nnx
import jax
from jax import random
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from rsed.bamdp import actor_critic
from rsed.critic import QHead
from rsed.critic import create_belief_critic_ensemble
from rsed.envs import create_location_bamdp
from rsed.inference import effective_sample_size
from rsed.inference import nominal_log_weights_from_alpha
from rsed.inference import resample_smc_belief
from rsed.inference import systematic_resampling
from rsed.inference.mala import create_mala_kernel
from rsed.policy import MLP
from rsed.policy import AttentionBeliefEncoder
from rsed.policy import BeliefGaussPolicy
from rsed.policy import GaussDecoder
from rsed.policy import Tanh


def rollout_with_belief_info(rng_key, alpha, policy, dynamics, num_time_steps, num_envs):
    """Roll out the trained policy, keeping per-step beliefs and BeliefInfo."""
    rng_key, belief_key, obs_key = random.split(rng_key, 3)
    belief = jax.vmap(dynamics.init_belief)(random.split(belief_key, num_envs))
    observation = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_envs))

    obs_cache = jnp.zeros((num_envs, num_time_steps + 1, dynamics.obs_dim)).at[:, 0].set(observation)
    design_cache = jnp.zeros((num_envs, num_time_steps, dynamics.design_dim))

    beliefs, infos, observations = [], [], []
    for t in range(num_time_steps):
        rng_key, policy_key, dyn_key, belief_key = random.split(rng_key, 4)
        _, design, _ = policy.sample(rng_key=policy_key, belief=belief, observation=observation)
        next_observation = dynamics.sample(
            rng_key=random.split(dyn_key, num_envs),
            alpha=alpha,
            belief=belief,
            observation=observation,
            design=design,
        )
        obs_cache = obs_cache.at[:, t + 1].set(next_observation)
        design_cache = design_cache.at[:, t].set(design)
        belief, info = dynamics.update_belief(
            rng_key=random.split(belief_key, num_envs),
            alpha=alpha,
            belief=belief,
            observations=obs_cache,
            designs=design_cache,
            time_index=t + 1,
        )
        observation = next_observation
        beliefs.append(belief)
        infos.append(info)
        observations.append(observation)

    stack = lambda xs: jax.tree.map(lambda *leaves: jnp.stack(leaves), *xs)
    return stack(beliefs), stack(infos), jnp.stack(observations), obs_cache, design_cache


def rejuvenate(rng_key, alpha, dynamics, belief, observations, designs, time_index, move):
    """Force one synthetic resample(+move) of a single belief cloud."""
    resample_key, move_key = random.split(rng_key)
    resampled = resample_smc_belief(
        rng_key=resample_key,
        belief=belief,
        resample_fn=systematic_resampling,
        ess_threshold=2.0,
    )
    if not move:
        return resampled
    moved, _ = dynamics.kernel.apply(
        rng_key=move_key,
        alpha=alpha,
        prior=dynamics.prior,
        likelihood=dynamics.likelihood,
        belief=resampled,
        observations=observations,
        designs=designs,
        time_index=time_index,
    )
    return moved


def encoder_outputs(alpha, policy, critics, belief, observation):
    """Embeddings, deterministic design, and per-head Q for a belief batch."""
    _, nominal_weights = jax.vmap(nominal_log_weights_from_alpha, in_axes=(0, None))(belief, alpha)
    policy_emb = policy.encoder(belief.particles, belief.weights, nominal_weights)
    critic_emb = critics.encoder(belief.particles, belief.weights, nominal_weights)
    _, _, design_mean = policy.sample(rng_key=random.PRNGKey(0), belief=belief, observation=observation)
    q_hidden = jnp.concatenate([critic_emb, observation], axis=-1)
    q_values = critics.evaluate_ensemble(q_hidden, design_mean)
    return policy_emb, critic_emb, design_mean, q_values


def drift(reference, other):
    rel = jnp.linalg.norm(other - reference, axis=-1) / (jnp.linalg.norm(reference, axis=-1) + 1e-8)
    return float(jnp.mean(rel))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=30)
    p.add_argument("--num-belief-particles", type=int, default=128)

    p.add_argument("--alpha", type=float, default=1.05)
    p.add_argument("--discount", type=float, default=0.995)

    p.add_argument("--mala-step-size", type=float, default=0.05)
    p.add_argument("--mala-num-moves", type=int, default=3)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--num-epochs", type=int, default=100)
    p.add_argument("--num-sim-envs", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-buffer-size", type=int, default=128)
    p.add_argument("--min-buffer-size", type=int, default=16)
    p.add_argument("--num-updates-per-epoch", type=int, default=30)
    p.add_argument("--num-design-samples", type=int, default=16)

    p.add_argument("--policy-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--polyak-lr", type=float, default=0.005)
    p.add_argument("--entropy-mult", type=float, default=0.2)

    p.add_argument("--encoder-hidden", type=int, default=128)
    p.add_argument("--encoder-num-heads", type=int, default=8)
    p.add_argument("--encoder-num-blocks", type=int, default=1)
    p.add_argument("--head-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--init-log-std", type=float, default=-0.5)
    p.add_argument("--num-heads", type=int, default=2)

    p.add_argument("--num-probe-envs", type=int, default=32)
    p.add_argument("--num-probe-clouds", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=10)

    args = p.parse_args()

    kernel = create_mala_kernel(step_size=args.mala_step_size, num_moves=args.mala_num_moves)
    env = create_location_bamdp(
        kernel=kernel,
        num_time_steps=args.num_time_steps,
        num_particles=args.num_belief_particles,
        ess_threshold=args.ess_threshold,
    )

    rngs = nnx.Rngs(args.seed)
    prior_mean = env.dynamics.prior.mean
    prior_std = jnp.sqrt(jnp.diag(env.dynamics.prior.cov))

    def make_encoder(rngs):
        return AttentionBeliefEncoder(
            particle_dim=env.param_dim,
            hidden_dim=args.encoder_hidden,
            num_heads=args.encoder_num_heads,
            num_blocks=args.encoder_num_blocks,
            output_dim=args.encoder_hidden,
            prior_mean=prior_mean,
            prior_std=prior_std,
            rngs=rngs,
        )

    def make_head(rngs):
        return QHead(
            decoder=MLP(
                input_dim=args.encoder_hidden + env.obs_dim + env.design_dim,
                hidden_dim=args.head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        )

    policy = BeliefGaussPolicy(
        encoder=make_encoder(rngs),
        decoder=GaussDecoder(
            input_dim=args.encoder_hidden + env.obs_dim,
            hidden_dim=args.head_hidden,
            output_dim=env.design_dim,
            init_log_std=args.init_log_std,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
        alpha=args.alpha,
    )
    critics = create_belief_critic_ensemble(
        encoder_factory=make_encoder,
        head_factory=make_head,
        num_heads=args.num_heads,
        alpha=args.alpha,
        rngs=rngs,
    )
    targets = nnx.clone(critics)

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch):
        if epoch % args.eval_every != 0:
            return
        print(f"training epoch {epoch}")

    rng_key, train_key = random.split(rng_key)
    policy = actor_critic(
        rng_key=train_key,
        alpha=args.alpha,
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=env.dynamics,
        reward_fn=env.reward_fn,
        num_epochs=args.num_epochs,
        num_sim_envs=args.num_sim_envs,
        num_time_steps=env.num_time_steps,
        num_updates_per_epoch=args.num_updates_per_epoch,
        num_design_samples=args.num_design_samples,
        max_buffer_size=args.max_buffer_size,
        min_buffer_size=args.min_buffer_size,
        batch_size=args.batch_size,
        discount=args.discount,
        policy_lr=args.policy_lr,
        critic_lr=args.critic_lr,
        polyak_lr=args.polyak_lr,
        entropy_lr=None,
        entropy_mult=args.entropy_mult,
        callback=callback,
    )

    rng_key, rollout_key = random.split(rng_key)
    beliefs, infos, observations, obs_cache, design_cache = rollout_with_belief_info(
        rng_key=rollout_key,
        alpha=args.alpha,
        policy=policy,
        dynamics=env.dynamics,
        num_time_steps=env.num_time_steps,
        num_envs=args.num_probe_envs,
    )

    M = args.num_belief_particles
    ess_fraction = jax.vmap(jax.vmap(lambda b: effective_sample_size(b.log_weights)))(beliefs) / M
    resample_rate = float(jnp.mean(infos.resampled))
    uniform_fraction = float(jnp.mean(ess_fraction > 0.999))
    print("\n--- alternation diagnostics (trained policy, on-policy rollouts) ---")
    print(f"inner resample-move rate per step:            {resample_rate:.3f}")
    print(f"fraction of decision-time clouds w/ uniform w: {uniform_fraction:.3f}")
    print(
        "ESS/M over all decision times: "
        f"mean={float(jnp.mean(ess_fraction)):.3f}, "
        f"p10={float(jnp.quantile(ess_fraction, 0.1)):.3f}, "
        f"p50={float(jnp.quantile(ess_fraction, 0.5)):.3f}, "
        f"p90={float(jnp.quantile(ess_fraction, 0.9)):.3f}"
    )

    # Probe set: weighted (non-uniform) clouds, flattened over (t, env).
    flat_beliefs = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), beliefs)
    flat_obs = observations.reshape((-1, env.obs_dim))
    flat_t = jnp.broadcast_to(
        jnp.arange(1, env.num_time_steps + 1)[:, None], ess_fraction.shape
    ).reshape(-1)
    flat_env = jnp.broadcast_to(
        jnp.arange(args.num_probe_envs)[None, :], ess_fraction.shape
    ).reshape(-1)
    weighted = jnp.where(ess_fraction.reshape(-1) < 0.999)[0]
    picks = weighted[: args.num_probe_clouds]
    print(f"probe clouds: {picks.shape[0]} weighted clouds out of {flat_t.shape[0]} decision times")

    probe_beliefs = jax.tree.map(lambda x: x[picks], flat_beliefs)
    probe_obs = flat_obs[picks]
    probe_obs_cache = obs_cache[flat_env[picks]]
    probe_design_cache = design_cache[flat_env[picks]]
    probe_time = flat_t[picks]

    def rejuvenate_batch(seed, move):
        keys = random.split(random.PRNGKey(seed), picks.shape[0])
        return jax.vmap(
            lambda key, b, o, d, t: rejuvenate(key, args.alpha, env.dynamics, b, o, d, t, move)
        )(keys, probe_beliefs, probe_obs_cache, probe_design_cache, probe_time)

    base = encoder_outputs(args.alpha, policy, critics, probe_beliefs, probe_obs)
    resampled_only = encoder_outputs(
        args.alpha, policy, critics, rejuvenate_batch(seed=1, move=False), probe_obs
    )
    moved_a = encoder_outputs(args.alpha, policy, critics, rejuvenate_batch(seed=2, move=True), probe_obs)
    moved_b = encoder_outputs(args.alpha, policy, critics, rejuvenate_batch(seed=3, move=True), probe_obs)

    def report(label, reference, other):
        pol_e, cri_e, act, q = reference
        pol_e2, cri_e2, act2, q2 = other
        print(f"\n--- {label} ---")
        print(f"policy embedding rel. drift: {drift(pol_e, pol_e2):.4f}")
        print(f"critic embedding rel. drift: {drift(cri_e, cri_e2):.4f}")
        print(f"design mean abs. drift:      {float(jnp.mean(jnp.abs(act - act2))):.4f} (designs in [-1, 1])")
        q_scale = float(jnp.std(q)) + 1e-8
        print(f"Q abs. drift:                {float(jnp.mean(jnp.abs(q - q2))):.4f} (Q std over probe set: {q_scale:.4f})")

    report("weighted cloud vs synthetic resample (no move)", base, resampled_only)
    report("weighted cloud vs synthetic resample-move", base, moved_a)
    report("noise floor: two independent resample-moves", moved_a, moved_b)


if __name__ == "__main__":
    main()
