"""Kalman-versus-IBIS policy-gradient study definitions and task enumeration."""

from pathlib import Path

from flax import nnx

from experiments.shared.config import read_toml
from experiments.shared.networks import build_policy as pooling_policy
from experiments.shared.networks import policy_settings
from experiments.shared.tasks import training_task
from robayesed.envs import create_linear_bamdp
from robayesed.envs import create_linear_kalman_bamdp
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_cov_proposal


def create_evaluation_env(config: dict):
    """Use exact Kalman inference for the common training-monitoring objective."""
    return create_linear_kalman_bamdp().with_objective(config["robustness"].get("objective", "sibson"))


def create_training_env(config: dict):
    """Select the configured belief approximation, retaining the same physical model."""
    if config["run"]["backend"] == "kalman":
        return create_evaluation_env(config)
    if config["run"]["backend"] != "ibis":
        raise ValueError("backend must be kalman or ibis")
    return create_linear_bamdp(
        kernel=create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=config["ibis"]["rwmh_scale"]),
            num_moves=config["ibis"]["num_kernel_moves"],
        ),
        num_particles=config["simulation"]["num_belief_particles"],
        ess_threshold=config["ibis"]["belief_ess_threshold"],
    ).with_objective(config["robustness"].get("objective", "sibson"))


def build_policy(config: dict, model):
    """Construct the common history policy independently of the training filter."""
    return pooling_policy(
        policy_settings(config["policy"], prefix="policy_"),
        model,
        tokenizer="transition",
        rngs=nnx.Rngs(config["run"]["seed"]),
    )


def planned_tasks(*, config_path: Path | None, campaign: Path, kind: str, source_root: Path | None = None):
    """Preserve the original backend-major sweep and its 45 default tasks."""
    if kind not in ("all", "policies") or source_root is not None:
        raise ValueError("this study trains fresh comparison policies")
    path = config_path or Path(__file__).with_name("config.toml")
    source = read_toml(path)
    particles, moves = source["simulation"]["num_belief_particles"], source["ibis"]["num_kernel_moves"]
    settings = [("kalman", particles, moves)]
    settings += [("ibis", count, moves) for count in source["sweep"]["particle_counts"]]
    settings += [("ibis", particles, count) for count in source["sweep"]["kernel_moves"] if count != moves]
    return tuple(
        training_task(
            study="linear_inference_comparison",
            config=path,
            campaign=campaign,
            seed=seed,
            role=backend,
            alpha=source["robustness"]["alpha"],
            policy_id="kalman" if backend == "kalman" else f"ibis-p{count}-k{steps}",
            scenario=f"{backend}, particles={count}, moves={steps}",
            arguments=[
                "--backend",
                backend,
                "--seed",
                str(seed),
                "--num-belief-particles",
                str(count),
                "--num-kernel-moves",
                str(steps),
                "--wandb-group",
                campaign.name,
            ],
        )
        for backend, count, steps in settings
        for seed in source["sweep"]["seeds"]
    )
