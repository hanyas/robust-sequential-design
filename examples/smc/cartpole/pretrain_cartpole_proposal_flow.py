"""
Prior-predictive pre-training of the learned independence-MH flow proposal
for the cartpole BA-MDP, separated from the policy optimization. Fits the
history-conditioned normalizing-flow proposal to exact posterior draws from
the generative model and writes a timestamped checkpoint.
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
from rsed.inference import HistoryFlowProposal
from rsed.inference import PooledTransitionEncoder
from rsed.inference import pretrain_history_flow_proposal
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
    p.add_argument("--proposal-context-hidden", type=int, nargs="+", default=(256, 256))
    p.add_argument("--proposal-flow-layers", type=int, default=4)
    p.add_argument("--proposal-flow-conditioner-hidden", type=int, nargs="+", default=(128, 128))
    p.add_argument("--proposal-flow-init-log-scale", type=float, default=0.0)
    p.add_argument("--proposal-flow-log-scale-clip", type=float, default=3.0)

    p.add_argument("--proposal-pretrain-epochs", type=int, default=100)
    p.add_argument("--proposal-pretrain-trajectories", type=int, default=2048)
    p.add_argument("--proposal-pretrain-learning-rate", type=float, default=3e-4)
    p.add_argument("--proposal-pretrain-batch-size", type=int, default=128)
    p.add_argument("--max-gradient-norm", type=float, default=10.0)

    p.add_argument("--proposal-checkpoint", type=str, default="")
    p.add_argument("--proposal-checkpoint-dir", type=str, default="checkpoints")

    args = p.parse_args()

    # enable_compilation_cache()
    ssm = create_cartpole_ssm()
    rngs = nnx.Rngs(args.seed)
    rng_key = random.PRNGKey(args.seed)

    proposal = HistoryFlowProposal(
        encoder=PooledTransitionEncoder(
            obs_dim=ssm.obs_dim,
            design_dim=ssm.design_dim,
            hidden_dim=args.proposal_encoder_hidden,
            pooling_dim=args.proposal_encoder_pooling,
            rngs=rngs,
        ),
        hidden_dim=args.proposal_context_hidden,
        param_dim=ssm.param_dim,
        loc=ssm.prior.log_mean,
        scale=jnp.sqrt(jnp.diag(ssm.prior.log_cov)),
        num_layers=args.proposal_flow_layers,
        conditioner_hidden=args.proposal_flow_conditioner_hidden,
        bijector=Block(Lambda(jnp.exp), ndims=1),
        init_log_scale=args.proposal_flow_init_log_scale,
        log_scale_clip=args.proposal_flow_log_scale_clip,
        rngs=rngs,
    )

    checkpoint = select_checkpoint(
        args.proposal_checkpoint,
        args.proposal_checkpoint_dir,
        "cartpole_flow_proposal_*.pkl",
        title="Continue pre-training from a checkpoint:",
        opt_out_label="start a fresh proposal (prior warm-start)",
    )
    if checkpoint is not None:
        load_module_state(checkpoint, proposal)
        print(f"Continuing pre-training from {checkpoint}")

    checkpoint_dir = Path(args.proposal_checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output = checkpoint_dir / time.strftime("cartpole_flow_proposal_%Y%m%d_%H%M%S.pkl")
    print(
        f"Pre-training the flow proposal on {args.proposal_pretrain_trajectories} "
        f"prior-predictive simulations "
        f"({args.proposal_pretrain_trajectories * args.num_time_steps} rows, "
        f"{args.proposal_pretrain_epochs} epochs)"
    )

    def pretrain_callback(epoch, loss):
        print(f"Pre-train {epoch:3d}/{args.proposal_pretrain_epochs} | loss={float(loss):.3f}")
        save_module_state(output, proposal)

    pretrain_history_flow_proposal(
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
    print(f"\nSaved pre-trained flow proposal to {output}")


if __name__ == "__main__":
    main()
