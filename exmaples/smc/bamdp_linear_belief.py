"""
Score-climbing belief-conditioned policy for the linear BA-MDP.
"""

import argparse

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from rsed.bamdp.smc import score_climbing
from rsed.envs import create_linear_bamdp, create_linear_mdp, create_linear_ssm
from rsed.inference.mala import create_mala_kernel
from rsed.policy import (
    BeliefEncoder,
    BeliefGaussPolicy,
    GaussDecoder,
    Tanh,
)

TRUE_THETA = jnp.array([14.7, 0.0, 3.0])


def plot_trajectories(observations, designs, alpha):
    obs_dim = observations.shape[2]
    design_dim = designs.shape[2]
    n_rows = obs_dim + design_dim

    fig, axes = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]

    for i in range(obs_dim):
        axes[i].plot(observations[:, :, i].T, color="steelblue", alpha=0.4, lw=1)
        axes[i].set_ylabel(f"state[{i}]")
        axes[i].grid(True)

    for i in range(design_dim):
        axes[obs_dim + i].plot(designs[:, :, i].T, color="darkorange", alpha=0.4, lw=1)
        axes[obs_dim + i].set_ylabel(f"design[{i}]")
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.suptitle(f"BA-MDP belief policy on true system (alpha={alpha}, theta={TRUE_THETA})", fontsize=10)
    fig.tight_layout()
    plt.show()


def simulate_policy(
    rng_key,
    policy,
    init_obs,
    dynamics_fn,
    init_belief,
    belief_update,
    horizon,
    num_rollouts,
    num_belief_particles,
):
    """Roll out batched trajectories on the true MDP using the belief-policy mean."""
    obs_dim = init_obs.shape[-1]
    design_dim = policy.dim

    def single_rollout(rng_key):
        obs_cache = jnp.zeros((horizon + 1, obs_dim)).at[0].set(init_obs)
        design_cache = jnp.zeros((horizon, design_dim))

        rng_key, sub_key = random.split(rng_key)
        belief = init_belief(sub_key, num_belief_particles)

        def step(carry, rng_key_t):
            obs, belief, obs_cache, design_cache, t = carry
            batched_belief = jax.tree.map(lambda x: x[None], belief)
            design = policy.mean(batched_belief)[0]
            design_cache = design_cache.at[t].set(design)

            dyn_key, upd_key = random.split(rng_key_t)
            next_obs = dynamics_fn(dyn_key, obs, design)
            obs_cache = obs_cache.at[t + 1].set(next_obs)
            next_belief = belief_update(upd_key, belief, obs_cache, design_cache, t + 1)
            return (next_obs, next_belief, obs_cache, design_cache, t + 1), (obs, design)

        keys = random.split(rng_key, horizon)
        (last_obs, _, _, _, _), (all_obs, all_designs) = jax.lax.scan(
            f=step,
            init=(init_obs, belief, obs_cache, design_cache, 0),
            xs=keys,
        )
        return jnp.concatenate([all_obs, last_obs[None]], axis=0), all_designs

    keys = random.split(rng_key, num_rollouts)
    return jax.vmap(single_rollout)(keys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=50)

    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--slew-rate", type=float, default=0.0)
    p.add_argument("--ess-threshold", type=float, default=0.75)

    p.add_argument("--mala-step-size", type=float, default=0.05)
    p.add_argument("--mala-num-moves", type=int, default=3)

    p.add_argument("--num-epochs", type=int, default=25)
    p.add_argument("--num-history-particles", type=int, default=256)
    p.add_argument("--num-belief-particles", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)

    p.add_argument("--encoder-hidden-dim", type=int, default=128)
    p.add_argument("--encoder-num-heads", type=int, default=4)
    p.add_argument("--encoder-num-seeds", type=int, default=1)
    p.add_argument("--encoder-num-blocks", type=int, default=2)
    p.add_argument("--encoder-mlp-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--encoder-out-dim", type=int, default=128)

    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--init-log-std", type=float, default=jnp.log(3.0).item())

    p.add_argument("--num-rollouts", type=int, default=16)
    p.add_argument("--eval-num-belief-particles", type=int, default=128)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    ssm = create_linear_ssm(horizon=args.horizon)
    kernel = create_mala_kernel(
        step_size=args.mala_step_size,
        num_moves=args.mala_num_moves,
    )
    env = create_linear_bamdp(
        kernel=kernel,
        alpha=args.alpha,
        horizon=ssm.horizon,
        ess_threshold=args.ess_threshold,
    )
    mdp = create_linear_mdp(theta=TRUE_THETA, horizon=ssm.horizon)

    rngs = nnx.Rngs(args.seed)

    encoder = BeliefEncoder(
        particle_dim=env.param_dim,
        hidden_dim=args.encoder_hidden_dim,
        num_heads=args.encoder_num_heads,
        num_seeds=args.encoder_num_seeds,
        num_blocks=args.encoder_num_blocks,
        mlp_hidden=args.encoder_mlp_hidden,
        out_dim=args.encoder_out_dim,
        rngs=rngs,
    )
    decoder = GaussDecoder(
        in_dim=args.encoder_out_dim,
        hidden_sizes=args.head_hidden,
        out_dim=env.design_dim,
        init_log_std=args.init_log_std,
        rngs=rngs,
    )
    policy = BeliefGaussPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
        alpha=args.alpha,
    )

    def callback(epoch, avg_reward):
        print(f"Epoch {epoch + 1:3d} | Reward={float(avg_reward):.4f}")

    rng_key = random.PRNGKey(args.seed)
    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        num_epochs=args.num_epochs,
        horizon=env.horizon,
        num_history_particles=args.num_history_particles,
        num_belief_particles=args.num_belief_particles,
        batch_size=args.batch_size,
        init_obs=env.init_obs,
        init_belief=env.init_belief,
        dynamics_fn=env.dynamics_fn,
        belief_update=env.belief_update,
        reward_fn=env.reward_fn,
        policy=policy,
        learning_rate=args.learning_rate,
        slew_rate=args.slew_rate,
        temperature=args.temperature,
        ess_threshold=args.ess_threshold,
        callback=callback,
    )

    print("\nTraining complete.")

    if args.no_plot:
        return

    rng_key, sub_key = random.split(rng_key)
    all_obs, all_designs = simulate_policy(
        rng_key=sub_key,
        policy=policy,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        init_belief=env.init_belief,
        belief_update=env.belief_update,
        horizon=mdp.horizon,
        num_rollouts=args.num_rollouts,
        num_belief_particles=args.eval_num_belief_particles,
    )
    plot_trajectories(all_obs, all_designs, args.alpha)


if __name__ == "__main__":
    main()
