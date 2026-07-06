"""
Prior-predictive pre-training of the learned independence-MH Gaussian
proposal for the cartpole BA-MDP, separated from the policy optimization --
the Gaussian counterpart of ``pretrain_cartpole_proposal.py``. Fits the
history-conditioned Gaussian proposal to exact posterior draws from the
generative model and writes a timestamped checkpoint.
"""

import argparse
from pathlib import Path
import time

from distrax import Block
from distrax import Lambda
from flax import nnx
from jax import random
import jax.numpy as jnp

from rsed.envs import create_cartpole_ssm
from rsed.inference import HistoryGaussProposal
from rsed.inference import PooledTransitionEncoder
from rsed.inference import pretrain_history_gauss_proposal
from rsed.utils import enable_compilation_cache
from rsed.utils import load_module_state
from rsed.utils import save_module_state
from rsed.utils import select_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-time-steps", type=int, default=50)

    p.add_argument("--proposal-encoder-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--proposal-encoder-pooling", type=int, default=128)
    p.add_argument("--proposal-head-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--proposal-init-log-std", type=float, default=0.0)
    p.add_argument("--proposal-min-log-std", type=float, default=-5.0)
    p.add_argument("--proposal-max-log-std", type=float, default=3.0)

    p.add_argument("--proposal-pretrain-epochs", type=int, default=100)
    p.add_argument("--proposal-pretrain-trajectories", type=int, default=2048)
    p.add_argument("--proposal-pretrain-learning-rate", type=float, default=3e-4)
    p.add_argument("--proposal-pretrain-batch-size", type=int, default=64)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)

    p.add_argument("--proposal-checkpoint", type=str, default="")
    p.add_argument("--proposal-checkpoint-dir", type=str, default="checkpoints")

    args = p.parse_args()

    # enable_compilation_cache()
    ssm = create_cartpole_ssm()
    rngs = nnx.Rngs(args.seed)
    rng_key = random.PRNGKey(args.seed)

    proposal = HistoryGaussProposal(
        encoder=PooledTransitionEncoder(
            obs_dim=ssm.obs_dim,
            design_dim=ssm.design_dim,
            hidden_dim=args.proposal_encoder_hidden,
            pooling_dim=args.proposal_encoder_pooling,
            rngs=rngs,
        ),
        hidden_dim=args.proposal_head_hidden,
        param_dim=ssm.param_dim,
        loc=ssm.prior.log_mean,
        scale=jnp.sqrt(jnp.diag(ssm.prior.log_cov)),
        bijector=Block(Lambda(jnp.exp), ndims=1),
        init_log_std=args.proposal_init_log_std,
        min_log_std=args.proposal_min_log_std,
        max_log_std=args.proposal_max_log_std,
        rngs=rngs,
    )

    checkpoint = select_checkpoint(
        args.proposal_checkpoint,
        args.proposal_checkpoint_dir,
        "cartpole_gauss_proposal_*.pkl",
        title="Continue pre-training from a checkpoint:",
        opt_out_label="start a fresh proposal (prior warm-start)",
    )
    if checkpoint is not None:
        load_module_state(checkpoint, proposal)
        print(f"Continuing pre-training from {checkpoint}")

    checkpoint_dir = Path(args.proposal_checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output = checkpoint_dir / time.strftime("cartpole_gauss_proposal_%Y%m%d_%H%M%S.pkl")
    print(
        f"Pre-training the Gaussian proposal on {args.proposal_pretrain_trajectories} "
        f"prior-predictive simulations "
        f"({args.proposal_pretrain_trajectories * args.num_time_steps} rows, "
        f"{args.proposal_pretrain_epochs} epochs)"
    )

    def pretrain_callback(epoch, loss):
        print(f"Pre-train {epoch:3d}/{args.proposal_pretrain_epochs} | loss={float(loss):.3f}")
        save_module_state(output, proposal)

    pretrain_history_gauss_proposal(
        rng_key=rng_key,
        proposal=proposal,
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        num_time_steps=args.num_time_steps,
        num_trajectories=args.proposal_pretrain_trajectories,
        num_epochs=args.proposal_pretrain_epochs,
        batch_size=args.proposal_pretrain_batch_size,
        learning_rate=args.proposal_pretrain_learning_rate,
        max_gradient_norm=args.max_gradient_norm,
        callback=pretrain_callback,
    )
    print(f"\nSaved pre-trained Gaussian proposal to {output}")


if __name__ == "__main__":
    main()
