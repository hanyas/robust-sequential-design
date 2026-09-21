"""Risk-sensitive soft actor-critic on the linear MDP."""

import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
from distrax import Block
from flax import nnx
from jax import random
from jax.scipy.special import logsumexp

from robayesed.critic import CriticHead
from robayesed.critic import create_recurrent_critic_ensemble
from robayesed.envs import create_linear_mdp
from robayesed.mdp import actor_critic
from robayesed.mdp import execute_policy
from robayesed.policy import MLP
from robayesed.policy import GaussRecurrentPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import RecurrentEncoder
from robayesed.policy import Tanh
from robayesed.utils import format_metrics


def plot_trajectories(observations, designs):
    obs_dim = observations.shape[2]
    design_dim = designs.shape[2]
    n_rows = obs_dim + design_dim

    fig, _ = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=False)
    axes = fig.axes

    for i in range(obs_dim):
        axes[i].plot(observations[:, :, i].T, color="steelblue", alpha=0.4, lw=1)
        axes[i].set_ylabel(f"state[{i}]")
        axes[i].grid(True)

    for i in range(design_dim):
        axes[obs_dim + i].plot(designs[:, :, i].T, color="darkorange", alpha=0.4, lw=1)
        axes[obs_dim + i].set_ylabel(f"design[{i}]")
        axes[obs_dim + i].grid(True)

    axes[-1].set_xlabel("time step")
    fig.suptitle("MDP RSAC policy", fontsize=10)
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-sim-envs", type=int, default=64)
    p.add_argument("--num-time-steps", type=int, default=100)

    p.add_argument("--risk-param", type=float, default=0.01)
    p.add_argument("--discount", type=float, default=0.99)
    p.add_argument("--slew-rate", type=float, default=0.0)

    p.add_argument("--num-learning-epochs", type=int, default=100)
    p.add_argument("--num-shared-updates", type=int, default=64)
    p.add_argument("--shared-batch-size", type=int, default=32)
    p.add_argument("--max-buffer-size", type=int, default=10_000)
    p.add_argument("--min-buffer-size", type=int, default=1000)
    p.add_argument("--num-design-samples", type=int, default=16)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)

    p.add_argument("--policy-learning-rate", type=float, default=1e-4)
    p.add_argument("--critic-learning-rate", type=float, default=3e-4)
    p.add_argument("--polyak-learning-rate", type=float, default=0.001)

    p.add_argument("--entropy-learning-rate", type=float, default=0.0)
    p.add_argument("--entropy-init-mult", type=float, default=0.2)
    p.add_argument("--entropy-decay-rate", type=float, default=0.0)

    p.add_argument("--policy-encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-encoder-cells", type=int, nargs="+", default=(64, 64))
    p.add_argument("--policy-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--policy-init-log-std", type=float, default=0.0)
    p.add_argument("--policy-min-log-std", type=float, default=-5.0)
    p.add_argument("--policy-max-log-std", type=float, default=2.0)

    p.add_argument("--critic-encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--critic-encoder-cells", type=int, nargs="+", default=(64, 64))
    p.add_argument("--critic-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--critic-ensemble-size", type=int, default=2)

    p.add_argument("--window-length", type=int, default=25)
    p.add_argument("--burn-in-length", type=int, default=0)

    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--num-eval-episodes", type=int, default=1024)
    p.add_argument("--no-plot", action="store_true")

    args = p.parse_args()

    TRUE_THETA = jnp.array([14.7, 0.0, 3.0])
    mdp = create_linear_mdp(theta=TRUE_THETA)

    rngs = nnx.Rngs(args.seed)

    def make_critic_encoder(rngs):
        return RecurrentEncoder(
            obs_dim=mdp.obs_dim,
            design_dim=mdp.design_dim,
            hidden_dim=args.critic_encoder_hidden,
            cell_dim=args.critic_encoder_cells,
            rngs=rngs,
        )

    def make_critic_head(rngs):
        return CriticHead(
            decoder=MLP(
                input_dim=args.critic_encoder_cells[-1] + mdp.design_dim,
                hidden_dim=args.critic_head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        )

    encoder = RecurrentEncoder(
        obs_dim=mdp.obs_dim,
        design_dim=mdp.design_dim,
        hidden_dim=args.policy_encoder_hidden,
        cell_dim=args.policy_encoder_cells,
        rngs=rngs,
    )
    decoder = MultiHeadGaussDecoder(
        input_dim=args.policy_encoder_cells[-1],
        hidden_dim=args.policy_head_hidden,
        output_dim=mdp.design_dim,
        init_log_std=args.policy_init_log_std,
        min_log_std=args.policy_min_log_std,
        max_log_std=args.policy_max_log_std,
        rngs=rngs,
    )
    policy = GaussRecurrentPolicy(
        encoder=encoder,
        decoder=decoder,
        bijector=Block(Tanh(), ndims=1),
    )
    critics = create_recurrent_critic_ensemble(
        encoder_factory=make_critic_encoder,
        head_factory=make_critic_head,
        num_heads=args.critic_ensemble_size,
        rngs=rngs,
    )
    targets = nnx.clone(critics)

    rng_key = random.PRNGKey(args.seed)

    def evaluation_callback(epoch):
        if epoch % args.eval_every != 0:
            return
        results = execute_policy(
            rng_key=random.fold_in(rng_key, epoch),
            policy=policy,
            dynamics=mdp.dynamics,
            reward_fn=mdp.reward_fn,
            slew_rate=args.slew_rate,
            num_time_steps=args.num_time_steps,
            num_sim_envs=args.num_eval_episodes,
            stochastic=True,
        )
        returns = results["rewards"].sum(axis=1)
        N = returns.shape[0]
        J_eta = (logsumexp(args.risk_param * returns) - jnp.log(N)) / args.risk_param
        base_entropy = policy.entropy()
        print(
            format_metrics(
                {
                    "eval/J_eta": float(J_eta),
                    "eval/return_mean": float(jnp.mean(returns)),
                    "eval/return_min": float(jnp.min(returns)),
                    "eval/return_max": float(jnp.max(returns)),
                    "policy/base_entropy": float(base_entropy),
                    "time/epoch": epoch,
                }
            )
        )

    rng_key, sub_key = random.split(rng_key)
    policy = actor_critic(
        rng_key=sub_key,
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=mdp.dynamics,
        reward_fn=mdp.reward_fn,
        risk_param=args.risk_param,
        discount=args.discount,
        slew_rate=args.slew_rate,
        entropy_init_mult=args.entropy_init_mult,
        num_time_steps=args.num_time_steps,
        num_sim_envs=args.num_sim_envs,
        max_buffer_size=args.max_buffer_size,
        min_buffer_size=args.min_buffer_size,
        window_length=args.window_length,
        burn_in_length=args.burn_in_length,
        num_learning_epochs=args.num_learning_epochs,
        num_shared_updates=args.num_shared_updates,
        shared_batch_size=args.shared_batch_size,
        num_design_samples=args.num_design_samples,
        policy_learning_rate=args.policy_learning_rate,
        critic_learning_rate=args.critic_learning_rate,
        polyak_learning_rate=args.polyak_learning_rate,
        entropy_learning_rate=args.entropy_learning_rate if args.entropy_learning_rate > 0.0 else None,
        entropy_decay_rate=args.entropy_decay_rate,
        max_gradient_norm=args.max_gradient_norm,
        evaluation_callback=evaluation_callback,
    )
    print("\nTraining complete.")

    if args.no_plot:
        return

    rng_key, sub_key = random.split(rng_key)
    result = execute_policy(
        rng_key=sub_key,
        policy=policy,
        dynamics=mdp.dynamics,
        reward_fn=mdp.reward_fn,
        slew_rate=args.slew_rate,
        num_time_steps=args.num_time_steps,
        num_sim_envs=args.num_eval_episodes,
        stochastic=False,
    )
    plot_trajectories(result["observations"], result["designs"])


if __name__ == "__main__":
    main()
