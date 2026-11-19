"""Normalized CES report densities on saved paths, in the original coordinates.

The reference measure is d(rho) d(w1) d(w2) d(u), with w3=1-w1-w2.
In particular, powering the log-normal density in u changes both the mean and
variance of log(u); it is not equivalent to powering a Gaussian in log(u).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import betaincinv, ndtri
from scipy.stats import qmc

from experiments.shared.artifacts import file_hash, mark_complete, verify_checksums, write_json
from experiments.studies.ces_contamination.study import create_model, model_settings
from robayesed.envs.models.elasticity import ElasticityPrior
from robayesed.evaluation.core import path_log_likelihoods


def normalizer_seed(evaluation_seed, replicate=0):
    key = f"ces-final-report-v1:{evaluation_seed}:{replicate}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little')


def uniform_bank(power, seed):
    values = qmc.Sobol(4, scramble=True, seed=seed).random_base2(power)
    return np.clip(values, np.nextafter(0., 1.), np.nextafter(1., 0.))


def powered_prior(prior, beta):
    """Return the exactly normalized density proportional to prior**beta."""
    if not isinstance(prior, ElasticityPrior) or not math.isfinite(beta) or beta <= 0:
        raise ValueError('a CES product prior and positive finite beta are required')
    rho = 1 + beta*(np.asarray(prior.rho_concentration)-1)
    weights = 1 + beta*(np.asarray(prior.alpha_concentration)-1)
    if np.any(rho <= 0) or np.any(weights <= 0):
        raise ValueError('powered Beta/Dirichlet density is not integrable')
    return ElasticityPrior(tuple(rho), jnp.asarray(weights),
        prior.u_log_loc + (1/beta-1)*prior.u_log_scale**2,
        prior.u_log_scale/math.sqrt(beta))


def parameter_bank(prior, beta, uniforms):
    """Inverse Rosenblatt transform of a nested four-dimensional Sobol bank."""
    p = powered_prior(prior, beta)
    v = np.asarray(uniforms)
    if v.ndim != 2 or v.shape[1] != 4 or not np.all((v > 0) & (v < 1)):
        raise ValueError('uniform bank must have shape (N,4) inside (0,1)')
    a = np.asarray(p.alpha_concentration)
    rho = .01 + .99*betaincinv(*p.rho_concentration, v[:,0])
    w1 = betaincinv(a[0], a[1]+a[2], v[:,1])
    fraction = betaincinv(a[1], a[2], v[:,2])
    w2 = (1-w1)*fraction
    w3 = (1-w1)*(1-fraction)
    u = np.exp(p.u_log_loc+p.u_log_scale*ndtri(v[:,3]))
    bank = np.column_stack((rho,w1,w2,w3,u))
    if not np.isfinite(bank).all() or np.any(u <= 0):
        raise FloatingPointError('nonfinite CES integration parameters')
    return bank


class CESReportScorer:
    """Exact nonlinear path likelihood integrated under a normalized powered prior."""

    def __init__(self, likelihood, prior, *, parameter_batch_size=4096, trajectory_batch_size=32):
        if not jax.config.jax_enable_x64:
            raise ValueError('report integration requires float64')
        if parameter_batch_size < 1 or trajectory_batch_size < 1:
            raise ValueError('batch sizes must be positive')
        powered_prior(prior, 1.)
        self.likelihood, self.prior = likelihood, prior
        self.parameter_batch_size, self.trajectory_batch_size = parameter_batch_size, trajectory_batch_size
        self._bank_source, self._banks = None, {}

        @jax.jit
        def integrate(theta, observations, designs, parameters, alpha, powered_lp, checkpoints):
            true_ll = path_log_likelihoods(likelihood, observations, designs, theta[:,None])[:,0]
            true_lp = jax.vmap(prior.log_prob)(theta)

            def step(state, candidates):
                candidates = jnp.broadcast_to(candidates, (len(theta), *candidates.shape))
                weights = alpha*path_log_likelihoods(likelihood, observations, designs, candidates)
                updated = jnp.stack((
                    jnp.logaddexp(state[0],jax.nn.logsumexp(weights,axis=1)),
                    jnp.logaddexp(state[1],jax.nn.logsumexp(2*weights,axis=1)),
                    jnp.maximum(state[2],jnp.max(weights,axis=1))))
                return updated, updated

            _, history = jax.lax.scan(step,jnp.full((3,len(theta)),-jnp.inf),parameters)
            selected = history[checkpoints//parameter_batch_size-1]
            log_z = selected[:,0]-jnp.log(checkpoints[:,None])
            return dict(log_scores=powered_lp[None]+alpha*true_ll[None]-log_z,
                        log_normalizers=log_z, ess=jnp.exp(2*selected[:,0]-selected[:,1]),
                        max_normalized_weight=jnp.exp(selected[:,2]-selected[:,0]),
                        true_log_likelihood=true_ll,true_log_prior=true_lp)

        self._integrate = integrate

    def score(self, theta, observations, designs, uniforms, *, alpha, objective, bank_powers):
        if objective not in ('log','sibson','arimoto') or not math.isfinite(alpha) or not 0 < alpha <= 1 or (objective == 'log' and alpha != 1):
            raise ValueError('invalid report objective or alpha')
        powers = list(bank_powers)
        if not powers or powers != sorted(set(powers)) or min(powers) < 1:
            raise ValueError('bank powers must be increasing positive integers')
        counts = np.asarray([2**p for p in powers],dtype=np.int64)
        theta, observations, designs = map(np.asarray,(theta,observations,designs))
        n = len(theta)
        if theta.shape != (n,5) or n < 1 or observations.shape != (n,designs.shape[1]+1,self.likelihood.obs_dim) or designs.shape != (n,observations.shape[1]-1,self.likelihood.design_dim):
            raise ValueError('invalid saved trajectory shapes')
        if uniforms.shape != (counts[-1],4) or np.any(counts % self.parameter_batch_size):
            raise ValueError('bank sizes must fit batches exactly')
        if not all(np.isfinite(x).all() for x in (theta,observations,designs)):
            raise ValueError('nonfinite saved inputs')
        beta = alpha if objective == 'arimoto' else 1.
        if self._bank_source is not uniforms:
            self._bank_source, self._banks = uniforms, {}
        if beta not in self._banks:
            self._banks[beta] = parameter_bank(self.prior,beta,uniforms)
        parameters = jnp.asarray(self._banks[beta].reshape(-1,self.parameter_batch_size,5))
        lp = np.asarray(jax.vmap(powered_prior(self.prior,beta).log_prob)(jnp.asarray(theta)))
        chunks = []
        for start in range(0,n,self.trajectory_batch_size):
            stop = min(start+self.trajectory_batch_size,n)
            chunk = self._integrate(jnp.asarray(theta[start:stop]),jnp.asarray(observations[start:stop]),
                jnp.asarray(designs[start:stop]),parameters,jnp.asarray(float(alpha)),
                jnp.asarray(lp[start:stop]),jnp.asarray(counts))
            chunks.append(jax.tree.map(np.asarray,chunk))
        result = {k:np.concatenate([c[k] for c in chunks],axis=1 if chunks[0][k].ndim==2 else 0) for k in chunks[0]}
        if not all(np.isfinite(x).all() for x in result.values()):
            raise FloatingPointError('nonfinite report scores or diagnostics')
        return result


def evaluate(source, output, *, policy_ids, bank_powers, replicate=0, trajectory_limit=None, scorer=None, uniforms=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not (source/'_SUCCESS').is_file():
        raise ValueError(f'incomplete input: {source}')
    verify_checksums(source)
    metadata = json.loads((source/'metadata.json').read_text())
    config = metadata['config']
    nominal, truth = model_settings(config['model']), model_settings(metadata['dgp'])
    if nominal.get('rating_num_levels',0) != 0 or truth.get('rating_num_levels',0) != 2 or any(truth.get(k) != nominal.get(k) for k in nominal.keys() | truth.keys() if k != 'rating_num_levels'):
        raise ValueError('requires unchanged CES prior and binary-response misspecification only')
    with np.load(source/'metrics.npz',allow_pickle=False) as saved:
        if json.loads(str(saved['metadata_json'].item())) != metadata:
            raise ValueError('saved metadata mismatch')
        ids = saved['policy_id'].tolist()
        if len(set(policy_ids)) != len(policy_ids) or not set(policy_ids) <= set(ids) or 'oracle' in policy_ids:
            raise ValueError('select unique existing nominal/robust policies')
        theta, observations, designs = (saved[k] for k in ('true_parameters','observations','designs'))
    n = len(theta) if trajectory_limit is None else trajectory_limit
    if not 1 <= n <= len(theta):
        raise ValueError('invalid trajectory limit')
    theta = theta[:n]
    seed = normalizer_seed(metadata['evaluation_seed'],replicate)
    if uniforms is None:
        uniforms = uniform_bank(max(bank_powers),seed)
    if scorer is None:
        model = create_model(config['model'])
        scorer = CESReportScorer(model.likelihood,model.prior)
    specs = {p['policy_id']:p for p in metadata['policies']}
    results, rows = [], []
    started = time.monotonic()
    for name in policy_ids:
        spec = specs[name]
        if model_settings(spec['train_model']) != nominal:
            raise ValueError('reports must use the nominal model')
        objective = 'log' if name == 'nominal' else config['experiment']['objective']
        i = ids.index(name)
        result = scorer.score(theta,observations[i,:n],designs[i,:n],uniforms,
                              alpha=spec['alpha'],objective=objective,bank_powers=bank_powers)
        results.append(result)
        for j,power in enumerate(bank_powers):
            row = dict(policy_id=name,objective=objective,alpha=spec['alpha'],bank_size=2**power,
                       expected_log_score=float(result['log_scores'][j].mean()),
                       ess_min=float(result['ess'][j].min()),ess_median=float(np.median(result['ess'][j])),
                       ess_below_100_fraction=float(np.mean(result['ess'][j]<100)),
                       max_normalized_weight=float(result['max_normalized_weight'][j].max()),
                       elapsed_seconds=time.monotonic()-started)
            if j:
                diff = result['log_scores'][j]-result['log_scores'][j-1]
                row.update(bank_change_mean_nats=float(diff.mean()),bank_change_absolute_p99=float(np.quantile(abs(diff),.99)),bank_change_max_absolute=float(abs(diff).max()))
            rows.append(row)
        print(json.dumps(rows[-1]),flush=True)
    output.mkdir(parents=True)
    provenance = dict(status='complete',source_dir=str(source.resolve()),source_metrics_sha256=file_hash(source/'metrics.npz'),
        source_metadata_sha256=file_hash(source/'metadata.json'),nominal_model=nominal,dgp=truth,
        training_seed=config['experiment']['seed'],evaluation_seed=metadata['evaluation_seed'],policy_ids=policy_ids,
        report_specs=[dict(policy_id=name,alpha=specs[name]['alpha'],objective='log' if name=='nominal' else config['experiment']['objective']) for name in policy_ids],
        bank_powers=list(bank_powers),normalizer_seed=seed,normalizer_replicate=replicate,num_trajectories=n,
        horizon=designs.shape[2],source_num_trajectories=len(observations[0]),scorer_sha256=file_hash(Path(__file__)),
        numerics=dict(enable_x64=bool(jax.config.jax_enable_x64),devices=[str(d) for d in jax.devices()]),
        integration='Nested scrambled Sobol integration under the analytically normalized powered Beta/Dirichlet/log-normal prior. Full nonlinear nominal path likelihood; true parameter excluded from integration bank.',
        density_coordinates='d(rho) d(w1) d(w2) d(u), w3=1-w1-w2. Powering density in u includes the log-normal Jacobian.',
        estimand='Expected natural log density of the normalized associated final report at the true parameter on each policy own saved history.',rows=rows)
    arrays = {k:np.stack([r[k] for r in results]) for k in results[0]}
    np.savez_compressed(output/'scores.npz',**arrays,true_parameters=theta,policy_id=np.asarray(policy_ids),metadata_json=np.array(json.dumps(provenance)))
    write_json(output/'summary.json',provenance)
    mark_complete(output,required=('scores.npz','summary.json'))
    return provenance
