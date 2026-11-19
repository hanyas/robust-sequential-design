"""Absolute final-report log densities on saved localization histories.

With a Gaussian prior, Arimoto's normalized powered prior is also Gaussian.
Integrating its tempered likelihood under that Gaussian avoids unstable
importance weights p(theta)**(alpha-1) in the tails. No true parameter is ever
inserted into the integration bank, and no trajectories or policies are run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from experiments.shared.artifacts import file_hash, mark_complete, verify_checksums, write_json
from experiments.studies.location_calibration_bias.study import create_model, model_settings
from robayesed.evaluation.core import path_log_likelihoods


def normalizer_seed(evaluation_seed, replicate=0):
    """Purpose-specific quadrature randomness, independent of saved rollouts."""
    key = f"location-final-report-v1:{evaluation_seed}:{replicate}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def normal_bank(dim, power, seed, proposal_scales=(1.,)):
    """Nested quadrature bank from an equally weighted Gaussian scale mixture.

    These Gaussians are integration proposals, never posterior approximations.
    The scorer corrects for their density using exact importance weights.
    """
    scales = np.asarray(proposal_scales, dtype=float)
    if scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("proposal scales must be finite and positive")
    uniforms = qmc.Sobol(dim + (len(scales) > 1), scramble=True, seed=seed).random_base2(power)
    z = ndtri(np.clip(uniforms[:, :dim], np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)))
    indices = (uniforms[:, -1] * len(scales)).astype(int) if len(scales) > 1 else np.zeros(len(z), dtype=int)
    return z * scales[indices, None]


class GaussianPriorReportScorer:
    """Integrate non-Gaussian reports with a Gaussian prior and exact likelihood."""

    def __init__(self, likelihood, prior, *, parameter_batch_size=4096, trajectory_batch_size=32, proposal_scales=(1.,)):
        if not jax.config.jax_enable_x64:
            raise ValueError("final-report integration requires float64")
        if parameter_batch_size < 1 or trajectory_batch_size < 1:
            raise ValueError("batch sizes must be positive")
        self.likelihood, self.prior = likelihood, prior
        self.parameter_batch_size = parameter_batch_size
        self.trajectory_batch_size = trajectory_batch_size
        self.proposal_scales = tuple(float(s) for s in proposal_scales)
        if not self.proposal_scales or any(not math.isfinite(s) or s <= 0 for s in self.proposal_scales):
            raise ValueError("proposal scales must be finite and positive")
        scales = jnp.asarray(self.proposal_scales)
        mean, cov = jnp.asarray(prior.mean), jnp.asarray(prior.cov)
        chol = jnp.linalg.cholesky(cov)
        dim = len(mean)
        gaussian_constant = 0.5 * (dim * jnp.log(2*jnp.pi) + jnp.linalg.slogdet(cov)[1])

        @jax.jit
        def integrate(theta, observations, designs, normals, alpha, beta, checkpoints):
            # beta=1 for Log/Sibson, beta=alpha for Arimoto.
            true_ll = path_log_likelihoods(likelihood, observations, designs, theta[:, None])[:, 0]
            true_lp = jax.vmap(prior.log_prob)(theta)
            powered_lp = beta * true_lp + (beta-1) * gaussian_constant + 0.5*dim*jnp.log(beta)

            def step(state, z):
                parameters = mean + z @ chol.T / jnp.sqrt(beta)
                candidates = jnp.broadcast_to(parameters, (len(theta), *parameters.shape))
                log_weights = alpha * path_log_likelihoods(likelihood, observations, designs, candidates)
                # Exact p_beta / g_beta correction; shared constants cancel.
                radius2 = jnp.sum(z*z, axis=1)
                log_proposal = jax.nn.logsumexp(
                    -.5*radius2[:, None]/scales**2 - dim*jnp.log(scales), axis=1
                ) - jnp.log(len(scales))
                log_weights += (-.5*radius2 - log_proposal)[None]
                log_sum = jnp.logaddexp(state[0], jax.nn.logsumexp(log_weights, axis=1))
                log_square_sum = jnp.logaddexp(state[1], jax.nn.logsumexp(2*log_weights, axis=1))
                maximum = jnp.maximum(state[2], jnp.max(log_weights, axis=1))
                updated = jnp.stack((log_sum, log_square_sum, maximum))
                return updated, updated

            _, history = jax.lax.scan(step, jnp.full((3, len(theta)), -jnp.inf), normals)
            selected = history[checkpoints // parameter_batch_size - 1]
            log_z = selected[:, 0] - jnp.log(checkpoints[:, None])
            scores = powered_lp[None] + alpha * true_ll[None] - log_z
            return dict(
                log_scores=scores, log_normalizers=log_z,
                ess=jnp.exp(2*selected[:, 0] - selected[:, 1]),
                max_normalized_weight=jnp.exp(selected[:, 2] - selected[:, 0]),
                true_log_likelihood=true_ll, true_log_prior=true_lp,
            )

        self._integrate = integrate

    def score(self, theta, observations, designs, normals, *, alpha, objective, bank_powers):
        if objective not in ("log", "sibson", "arimoto"):
            raise ValueError("unknown report objective")
        if not math.isfinite(alpha) or not 0 < alpha <= 1 or (objective == "log" and alpha != 1):
            raise ValueError("invalid report alpha")
        powers = list(bank_powers)
        if not powers or powers != sorted(set(powers)) or min(powers) < 1:
            raise ValueError("bank powers must be increasing positive integers")
        counts = np.asarray([2**p for p in powers], dtype=np.int64)
        theta, observations, designs, normals = map(np.asarray, (theta, observations, designs, normals))
        n, dim = theta.shape
        if n < 1 or dim != self.likelihood.param_dim or observations.shape != (n, designs.shape[1]+1, self.likelihood.obs_dim):
            raise ValueError("invalid saved trajectory shapes")
        if designs.shape != (n, observations.shape[1]-1, self.likelihood.design_dim):
            raise ValueError("invalid saved design shape")
        if normals.shape != (counts[-1], dim) or np.any(counts % self.parameter_batch_size):
            raise ValueError("bank sizes must fit the normal bank and parameter batches exactly")
        if not all(np.isfinite(a).all() for a in (theta, observations, designs, normals)):
            raise ValueError("nonfinite scorer inputs")
        z = jnp.asarray(normals.reshape(-1, self.parameter_batch_size, dim))
        beta = alpha if objective == "arimoto" else 1.0
        chunks = []
        for start in range(0, n, self.trajectory_batch_size):
            stop = min(start+self.trajectory_batch_size, n)
            chunk = self._integrate(
                jnp.asarray(theta[start:stop]), jnp.asarray(observations[start:stop]),
                jnp.asarray(designs[start:stop]), z, jnp.asarray(float(alpha)),
                jnp.asarray(float(beta)), jnp.asarray(counts),
            )
            chunks.append(jax.tree.map(np.asarray, chunk))
        result = {k: np.concatenate([c[k] for c in chunks], axis=1 if chunks[0][k].ndim == 2 else 0) for k in chunks[0]}
        if not all(np.isfinite(a).all() for a in result.values()):
            raise FloatingPointError("nonfinite report densities or normalizer diagnostics")
        return result


def evaluate(source, output, *, policy_ids, bank_powers, replicate=0, trajectory_limit=None, scorer=None, normals=None, proposal_scales=(1.,)):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not (source / "_SUCCESS").is_file():
        raise ValueError(f"incomplete input: {source}")
    verify_checksums(source)
    metadata = json.loads((source / "metadata.json").read_text())
    config = metadata["config"]
    model = create_model(config["model"])
    nominal = model_settings(config["model"])
    truth = model_settings(metadata["dgp"])
    if truth.get("observation_bias") != -2.0 or nominal.get("observation_bias", 0) != 0:
        raise ValueError("this campaign requires the original bias=-2 experiment")
    if any(truth[k] != nominal[k] for k in nominal if k != "observation_bias"):
        raise ValueError("unexpected prior/likelihood change")
    with np.load(source / "metrics.npz", allow_pickle=False) as saved:
        if json.loads(str(saved["metadata_json"].item())) != metadata:
            raise ValueError("saved metadata mismatch")
        ids = saved["policy_id"].tolist()
        if len(set(policy_ids)) != len(policy_ids) or not set(policy_ids) <= set(ids) or "oracle" in policy_ids:
            raise ValueError("select unique existing nominal/robust policies")
        theta = saved["true_parameters"]
        observations, designs = saved["observations"], saved["designs"]
    n = len(theta) if trajectory_limit is None else trajectory_limit
    if not 1 <= n <= len(theta):
        raise ValueError("invalid trajectory limit")
    theta = theta[:n]
    bank_seed = normalizer_seed(metadata["evaluation_seed"], replicate)
    if normals is None:
        normals = normal_bank(model.likelihood.param_dim, max(bank_powers), bank_seed, proposal_scales)
    if scorer is None:
        scorer = GaussianPriorReportScorer(model.likelihood, model.prior, proposal_scales=proposal_scales)
    if scorer.proposal_scales != tuple(proposal_scales):
        raise ValueError("scorer and quadrature proposal differ")
    specs = {p["policy_id"]: p for p in metadata["policies"]}
    results, rows = [], []
    started = time.monotonic()
    for name in policy_ids:
        spec = specs[name]
        objective = "log" if name == "nominal" else config["experiment"]["objective"]
        if model_settings(spec["train_model"]) != nominal:
            raise ValueError("report must use the nominal training model")
        i = ids.index(name)
        result = scorer.score(theta, observations[i, :n], designs[i, :n], normals,
                              alpha=spec["alpha"], objective=objective, bank_powers=bank_powers)
        results.append(result)
        for j, power in enumerate(bank_powers):
            row = dict(policy_id=name, objective=objective, alpha=spec["alpha"],
                       bank_size=2**power, expected_log_score=float(result["log_scores"][j].mean()),
                       ess_min=float(result["ess"][j].min()), ess_median=float(np.median(result["ess"][j])),
                       ess_below_100_fraction=float(np.mean(result["ess"][j] < 100)),
                       max_normalized_weight=float(result["max_normalized_weight"][j].max()),
                       elapsed_seconds=time.monotonic()-started)
            if j:
                difference = result["log_scores"][j]-result["log_scores"][j-1]
                row.update(bank_change_mean_nats=float(difference.mean()),
                           bank_change_absolute_p99=float(np.quantile(np.abs(difference), .99)),
                           bank_change_max_absolute=float(np.max(np.abs(difference))))
            rows.append(row)
        print(json.dumps(rows[-1]), flush=True)
    output.mkdir(parents=True)
    provenance = dict(
        status="complete", source_dir=str(source.resolve()), source_metrics_sha256=file_hash(source/"metrics.npz"),
        source_metadata_sha256=file_hash(source/"metadata.json"), nominal_model=nominal, dgp=truth,
        training_seed=config["experiment"]["seed"], evaluation_seed=metadata["evaluation_seed"],
        policy_ids=policy_ids, report_specs=[dict(policy_id=n, alpha=specs[n]["alpha"], objective="log" if n == "nominal" else config["experiment"]["objective"]) for n in policy_ids],
        bank_powers=list(bank_powers), normalizer_seed=bank_seed, normalizer_replicate=replicate,
        proposal_scales=list(proposal_scales),
        num_trajectories=n, horizon=designs.shape[2], source_num_trajectories=len(observations[0]),
        scorer_sha256=file_hash(Path(__file__)), numerics=dict(enable_x64=bool(jax.config.jax_enable_x64), devices=[str(d) for d in jax.devices()]),
        integration="Scrambled Sobol importance quadrature under a Gaussian scale-mixture proposal, with exact density correction. Its base is the nominal prior for Log/Sibson and the analytically normalized powered prior for Arimoto. The full nonlinear likelihood is evaluated; no Gaussian posterior approximation. Prefixes are nested and true parameters are excluded from integration banks.",
        estimand="Expected natural log density of the corresponding normalized final report at the saved true parameter, on that policy's saved final histories.",
        rows=rows,
    )
    arrays = {k: np.stack([r[k] for r in results]) for k in results[0]}
    np.savez_compressed(output/"scores.npz", **arrays, true_parameters=theta,
                        policy_id=np.asarray(policy_ids), metadata_json=np.array(json.dumps(provenance)))
    write_json(output/"summary.json", provenance)
    mark_complete(output, required=("scores.npz", "summary.json"))
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy-id", nargs="+", required=True)
    parser.add_argument("--bank-powers", nargs="+", type=int, default=[18, 20])
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--trajectory-limit", type=int)
    parser.add_argument("--proposal-scales", nargs="+", type=float, default=[1.])
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    evaluate(args.evaluation_dir, args.output_dir, policy_ids=args.policy_id, bank_powers=args.bank_powers,
             replicate=args.replicate, trajectory_limit=args.trajectory_limit, proposal_scales=args.proposal_scales)


if __name__ == "__main__":
    main()
