"""
Score-climbing belief-conditioned policy for the linear BA-MDP.
"""

import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random

from rsed.bamdp.smc import score_climbing
from rsed.envs import create_linear_bamdp, create_linear_mdp, create_linear_ssm
from rsed.inference.mala import create_mala_kernel
from rsed.policy import BeliefEncoder, BeliefGaussPolicy, GaussDecoder, Tanh
from rsed.utils import policy_evaluation_for_bamdp

TRUE_THETA = jnp.array([14.7, 0.0, 3.0])


def plot_trajectories(observations, designs):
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
    fig.suptitle("BA-MDP belief policy on true system", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-time-steps", type=int, default=50)
    p.add_argument("--num-history-particles", type=int, default=256)
    p.add_argument("--num-belief-particles", type=int, default=64)
    p.add_argument("--num-rollouts", type=int, default=1024)

    p.add_argument("--encoder-hidden-dim", type=int, default=128)
    p.add_argument("--encoder-num-heads", type=int, default=4)
    p.add_argument("--encoder-num-blocks", type=int, default=2)
    p.add_argument("--encoder-out-dim", type=int, default=128)
    p.add_argument("--head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--init-log-std", type=float, default=0.0)

    p.add_argument("--alpha", type=float, default=0.95)
    p.add_argument("--slew-rate", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--ess-threshold", type=float, default=0.5)

    p.add_argument("--mala-step-size", type=float, default=0.05)
    p.add_argument("--mala-num-moves", type=int, default=3)

    p.add_argument("--num-epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)

    args = p.parse_args()

    ssm = create_linear_ssm(num_time_steps=args.num_time_steps)
    kernel = create_mala_kernel(
        step_size=args.mala_step_size,
        num_moves=args.mala_num_moves,
    )
    env = create_linear_bamdp(
        kernel=kernel,
        alpha=args.alpha,
        num_time_steps=ssm.num_time_steps,
        ess_threshold=args.ess_threshold,
    )
    mdp = create_linear_mdp(theta=TRUE_THETA, num_time_steps=ssm.num_time_steps)

    rngs = nnx.Rngs(args.seed)

    encoder = BeliefEncoder(
        particle_dim=env.param_dim,
        hidden_dim=args.encoder_hidden_dim,
        num_heads=args.encoder_num_heads,
        num_blocks=args.encoder_num_blocks,
        out_dim=args.encoder_out_dim,
        rngs=rngs,
    )
    decoder = GaussDecoder(
        in_dim=args.encoder_out_dim + env.obs_dim,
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

    rng_key = random.PRNGKey(args.seed)

    def callback(epoch):
        returns, _, _ = policy_evaluation_for_bamdp(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            init_obs=mdp.init_obs,
            dynamics_fn=mdp.dynamics_fn,
            reward_fn=env.reward_fn,
            init_belief=env.init_belief,
            belief_update=env.belief_update,
            num_time_steps=mdp.num_time_steps,
            num_rollouts=args.num_rollouts,
            num_belief_particles=args.num_belief_particles,
        )
        avg_return = jnp.mean(returns)
        print(f"Epoch {epoch + 1:3d} | AvgReturn={float(avg_return):.4f}")

    rng_key, sub_key = random.split(rng_key)
    policy = score_climbing(
        rng_key=sub_key,
        num_time_steps=env.num_time_steps,
        num_history_particles=args.num_history_particles,
        num_belief_particles=args.num_belief_particles,
        init_obs=env.init_obs,
        init_belief=env.init_belief,
        dynamics_fn=env.dynamics_fn,
        belief_update=env.belief_update,
        reward_fn=env.reward_fn,
        slew_rate=args.slew_rate,
        policy=policy,
        temperature=args.temperature,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        ess_threshold=args.ess_threshold,
        callback=callback,
    )
    print("\nTraining complete.")

    rng_key, sub_key = random.split(rng_key)
    _, observations, designs = policy_evaluation_for_bamdp(
        rng_key=sub_key,
        policy=policy,
        init_obs=mdp.init_obs,
        dynamics_fn=mdp.dynamics_fn,
        reward_fn=env.reward_fn,
        init_belief=env.init_belief,
        belief_update=env.belief_update,
        num_time_steps=mdp.num_time_steps,
        num_rollouts=args.num_rollouts,
        num_belief_particles=args.num_belief_particles,
    )
    plot_trajectories(observations, designs)


if __name__ == "__main__":
    main()
