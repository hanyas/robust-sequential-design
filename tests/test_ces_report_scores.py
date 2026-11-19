"""Independent analytic checks for CES normalized reports and prior coordinates."""

import math
import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import betaln, gammaln
from scipy.stats import norm

from experiments.studies.ces_contamination.report_scores import CESReportScorer, powered_prior, parameter_bank, uniform_bank, normalizer_seed
from experiments.studies.ces_contamination.report_score_campaign import groups, converged
from robayesed.envs.models.elasticity import ElasticityPrior


class LogSensitivityLikelihood(NamedTuple):
    obs_dim: int = 1
    param_dim: int = 5
    design_dim: int = 1

    def log_prob(self,next_obs,theta,obs,design):
        return -.5*(next_obs[0]-jnp.log(theta[4]))**2-.5*jnp.log(2*jnp.pi)


@pytest.mark.parametrize('beta',[1.,.8,.5,.2])
def test_powered_ces_density_matches_original_density_power(beta):
    with jax.enable_x64(True):
        prior=ElasticityPrior((2.,3.),jnp.array([2.,3.,4.]),1.,3.)
        powered=powered_prior(prior,beta)
        theta=jnp.array([[.3,.2,.3,.5,.2],[.7,.4,.4,.2,8.],[.5,.1,.6,.3,300.]])
        logp=np.asarray(jax.vmap(prior.log_prob)(theta))
        logpb=np.asarray(jax.vmap(powered.log_prob)(theta))
        r=np.asarray(prior.rho_concentration);a=np.asarray(prior.alpha_concentration)
        rb=1+beta*(r-1);ab=1+beta*(a-1)
        log_b=lambda x: gammaln(x).sum()-gammaln(x.sum())
        log_c_r=(1-beta)*np.log(.99)+betaln(*rb)-beta*betaln(*r)
        log_c_a=log_b(ab)-beta*log_b(a)
        log_c_u=(1-beta)*np.log(prior.u_log_scale*np.sqrt(2*np.pi))-.5*np.log(beta)+(1-beta)*prior.u_log_loc+(1-beta)**2*prior.u_log_scale**2/(2*beta)
        np.testing.assert_allclose(logpb,beta*logp-(log_c_r+log_c_a+log_c_u),rtol=0,atol=2e-13)
        # Independent one-dimensional integration in log(u), including du/dlog(u).
        mu,s=prior.u_log_loc,prior.u_log_scale
        shifted=mu+(1/beta-1)*s*s
        f=lambda v: np.exp(beta*(norm.logpdf(v,mu,s)-v)+v-log_c_u)
        value,error=quad(f,shifted-12*s/np.sqrt(beta),shifted+12*s/np.sqrt(beta),epsabs=1e-10)
        assert abs(value-1)<1e-10 and error<1e-8


@pytest.mark.parametrize('objective,alpha',[('log',1.),('sibson',.8),('sibson',.2),('arimoto',.8),('arimoto',.2)])
def test_nonlinear_report_matches_analytic_log_normal_update(objective,alpha):
    with jax.enable_x64(True):
        prior=ElasticityPrior(u_log_loc=.4,u_log_scale=1.3)
        theta=np.array([[.4,.2,.3,.5,.3],[.6,.4,.4,.2,8.]])
        observations=np.array([[[0.],[1.2],[-.3]],[[0.],[.4],[.8]]])
        designs=np.zeros((2,2,1))
        scorer=CESReportScorer(LogSensitivityLikelihood(),prior,parameter_batch_size=512,trajectory_batch_size=1)
        result=scorer.score(theta,observations,designs,uniform_bank(16,27),alpha=alpha,objective=objective,bank_powers=[14,16])
        beta=alpha if objective=='arimoto' else 1.
        prior_mu=.4+(1/beta-1)*1.3**2
        variance=1/(beta/1.3**2+2*alpha)
        mean=variance*(prior_mu*beta/1.3**2+alpha*observations[:,1:,0].sum(axis=1))
        expected=np.log(2/.99)+norm.logpdf(np.log(theta[:,4]),mean,np.sqrt(variance))-np.log(theta[:,4])
        np.testing.assert_allclose(result['log_scores'][-1],expected,rtol=0,atol=3e-4)


@pytest.mark.parametrize('objective,alpha',[('log',1.),('sibson',.4),('arimoto',.4)])
def test_empty_history_returns_normalized_powered_prior(objective,alpha):
    with jax.enable_x64(True):
        prior=ElasticityPrior()
        theta=parameter_bank(prior,1.,uniform_bank(2,39))
        scorer=CESReportScorer(LogSensitivityLikelihood(),prior,parameter_batch_size=16)
        result=scorer.score(theta,np.zeros((4,1,1)),np.zeros((4,0,1)),uniform_bank(6,40),alpha=alpha,objective=objective,bank_powers=[4,6])
        expected=jax.vmap(powered_prior(prior,alpha if objective=='arimoto' else 1.).log_prob)(theta)
        np.testing.assert_allclose(result['log_scores'],np.broadcast_to(expected,(2,4)),atol=1e-12)
        np.testing.assert_allclose(result['log_normalizers'],0,atol=1e-12)


def test_truth_excluded_from_normalizer_alpha_one_and_nested_banks():
    with jax.enable_x64(True):
        prior=ElasticityPrior()
        theta=np.array([[.4,.2,.3,.5,.3],[.6,.4,.4,.2,8.]])
        scorer=CESReportScorer(LogSensitivityLikelihood(),prior,parameter_batch_size=32)
        uniforms=uniform_bank(10,normalizer_seed(10007))
        np.testing.assert_array_equal(uniforms[:256],uniform_bank(8,normalizer_seed(10007)))
        assert normalizer_seed(10007)!=normalizer_seed(10007,1)!=normalizer_seed(10009)
        results=[]
        for o in ('log','sibson','arimoto'):
            r=scorer.score(theta,np.tile([[[0.],[1.]]],(2,1,1)),np.zeros((2,1,1)),uniforms,alpha=1.,objective=o,bank_powers=[10])
            np.testing.assert_array_equal(r['log_normalizers'][:,0],r['log_normalizers'][:,1])
            results.append(r['log_scores'])
        np.testing.assert_array_equal(results[0],results[1])
        np.testing.assert_array_equal(results[0],results[2])


def test_ces_source_selection_has_exactly_seventeen_reports(tmp_path):
    for seed in (101,149):
        selected=list(groups(seed,10007,tmp_path))
        names=[('log' if p=='nominal' else g['objective'],p) for g in selected for p in g['policy_ids']]
        assert len(names)==len(set(names))==17
        assert all('/binary/' in g['source'] for g in selected)
        assert all('0p1' not in p for _,p in names)
        assert ('replication' in selected[0]['source'])==(seed==149)


def test_failed_normalization_blocks_selection():
    plan={'convergence':{'mean_absolute_change_nats':.01,'absolute_change_p99':.1}}
    summary={'bank_powers':[18,20],'rows':[{'bank_size':2**20,'bank_change_mean_nats':.02,'bank_change_absolute_p99':.05}]}
    assert not converged(summary,plan)
    summary['rows'][0]['bank_change_mean_nats']=.001
    assert converged(summary,plan)


def test_submission_chain_is_gated_and_capped(monkeypatch,tmp_path):
    from experiments.studies.ces_contamination import report_score_campaign as campaign
    commands=[]
    monkeypatch.setattr(campaign,'read_plan',lambda root: {'pilot_cases':[{}]*8})
    def run(command,**kwargs):
        if command[0]=='squeue':return '123|gres:gpu:2\n123|gres:gpu:2\n124|N/A\n'
        commands.append(command)
        return str(200+len(commands))+'\n'
    monkeypatch.setattr(campaign.subprocess,'check_output',run)
    campaign.submit(tmp_path)
    assert len(commands)==4
    assert '--array=0-7%6' in commands[0] and '--dependency=afterany:123' in commands[0]
    assert '--dependency=afterok:201' in commands[1]
    assert '--array=0-9%6' in commands[2] and '--dependency=afterok:202' in commands[2]
    assert '--dependency=afterok:203' in commands[3]
    assert all('--kill-on-invalid-dep=yes' in c for c in commands)
    assert json.loads((tmp_path/'submission.json').read_text())['status']=='submitted'
    with pytest.raises(FileExistsError):campaign.submit(tmp_path)


def test_saved_binary_paths_score_under_actual_ces_nominal_model(tmp_path):
    from experiments.studies.ces_contamination.report_scores import evaluate
    from experiments.shared.artifacts import mark_complete,write_json
    with jax.enable_x64(True):
        source=tmp_path/'input';source.mkdir()
        metadata=dict(config=dict(model={},experiment=dict(objective='arimoto',seed=101)),
            dgp=dict(rating_num_levels=2),evaluation_seed=10007,
            policies=[dict(policy_id='nominal',alpha=1.,train_model={}),
                      dict(policy_id='robust_0p2',alpha=.2,train_model={})])
        theta=parameter_bank(ElasticityPrior(),1.,uniform_bank(1,42))
        epsilon=2.**-22
        observations=np.array([[[[0.],[epsilon]],[[0.],[1-epsilon]]]]*2)
        designs=np.zeros((2,2,1,6))
        write_json(source/'metadata.json',metadata)
        np.savez_compressed(source/'metrics.npz',metadata_json=np.array(json.dumps(metadata)),
            policy_id=np.array(['nominal','robust_0p2']),true_parameters=theta,
            observations=observations,designs=designs)
        mark_complete(source,required=('metadata.json','metrics.npz'))
        result=evaluate(source,tmp_path/'output',policy_ids=['nominal','robust_0p2'],bank_powers=[12,14])
        assert result['horizon']==1 and result['num_trajectories']==2
        assert result['dgp']['rating_num_levels']==2
        assert np.isfinite([r['expected_log_score'] for r in result['rows']]).all()
        assert (tmp_path/'output/_SUCCESS').is_file()
