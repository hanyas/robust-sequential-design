"""Batch final-report scoring of the retained CES sPCE trajectories."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np

from experiments.shared.artifacts import file_hash, mark_complete, verify_checksums, write_json
from experiments.shared.statistics import crossed_bootstrap_means
from experiments.studies.ces_contamination.report_scores import (
    CESReportScorer, evaluate, uniform_bank, normalizer_seed,
)
from experiments.studies.ces_contamination.study import create_model

SEEDS = [101,103,107,109,113,127,131,137,139,149]
BANKS = [10007,10009,10037,10039,10061,10067,10069,10079,10091,10093]
PILOT_CASES = [
    dict(seed=101,bank=10007,group="original_sibson",policy="nominal"),
    dict(seed=149,bank=10093,group="original_sibson",policy="nominal"),
    dict(seed=113,bank=10039,group="spectrum_sibson",policy="robust_0p9"),
    dict(seed=137,bank=10079,group="spectrum_arimoto",policy="robust_0p9"),
    dict(seed=113,bank=10039,group="original_sibson",policy="robust_0p6"),
    dict(seed=137,bank=10079,group="spectrum_arimoto",policy="robust_0p6"),
    dict(seed=127,bank=10061,group="original_sibson",policy="robust_0p2"),
    dict(seed=149,bank=10093,group="spectrum_arimoto",policy="robust_0p2"),
]


def groups(seed, bank, campaigns):
    original = "binary_sibson_20261004" if seed in SEEDS[:5] else "binary_sibson_replication_20261004"
    for cohort,name,objective,alphas in (
        (original,"original_sibson","sibson",[.8,.6,.4,.2]),
        ("binary_full_spectrum_20261004","spectrum_sibson","sibson",[.9,.7,.5,.3]),
        ("binary_full_spectrum_20261004","spectrum_arimoto","arimoto",[i/10 for i in range(9,1,-1)]),
    ):
        ids = [f"robust_{str(a).replace('.', 'p')}" for a in alphas]
        if name == "original_sibson":
            ids.insert(0,"nominal")
        yield dict(name=name,objective=objective,policy_ids=ids,
                   source=str(campaigns/cohort/"evaluations"/objective/"binary"/f"seed_{seed}"/f"bank_{bank}"))


def prepare(root, repository, remote_repository):
    if root.exists():
        raise FileExistsError(root)
    source = root/"source"
    source.mkdir(parents=True)
    ignore=shutil.ignore_patterns("__pycache__","*.pyc")
    shutil.copytree(repository/"robayesed",source/"robayesed",ignore=ignore)
    (source/"experiments/studies").mkdir(parents=True)
    for rel in ("experiments/__init__.py","experiments/studies/__init__.py"):
        p=repository/rel
        if p.exists():shutil.copy2(p,source/rel)
    shutil.copytree(repository/"experiments/shared",source/"experiments/shared",ignore=ignore)
    shutil.copytree(repository/"experiments/studies/ces_contamination",source/"experiments/studies/ces_contamination",ignore=ignore)
    plan=dict(training_seeds=SEEDS,evaluation_seeds=BANKS,alphas=[i/10 for i in range(9,1,-1)],
              input_campaigns=str(remote_repository/"experiments/artifacts/ces_contamination/campaigns"),
              pilot_cases=PILOT_CASES,pilot_trajectory_count=256,pilot_bank_powers=[18,20,22],pilot_replicates=[0,1],
              production_bank_powers=[18,20], max_bank_power=24,
              convergence=dict(mean_absolute_change_nats=.01,absolute_change_p99=.10),
              conditions=["binary"],num_trajectories=4096,bootstrap_draws=8192,bootstrap_seed=90871,
              density_coordinates="rho, w1, w2, u; w3=1-w1-w2; density relative to du, not dlog(u)",
              report_metric="mean log normalized associated final report density at the true parameter",
              policy_count_per_seed=17,policy_bank_cells=1700,
              alpha_0p1="Excluded: incomplete training-seed sets. No training or rollout generation.",
              scheduling=dict(partition="delta",max_gpus=6,array_tasks=10,batch_unit="one training seed; all ten banks and all reports"))
    write_json(root/"plan.json",plan)
    inventory = []
    for seed in SEEDS:
        for bank in BANKS:
            for group in groups(seed,bank,Path(plan['input_campaigns'])):
                local = repository/Path(group['source']).relative_to(remote_repository)
                if not (local/'_SUCCESS').is_file():
                    raise ValueError(f'missing completed input: {local}')
                checksums=json.loads((local/'checksums.json').read_text())
                inventory.append(dict(**group,training_seed=seed,evaluation_seed=bank,
                    metrics_sha256=checksums['metrics.npz'],metadata_sha256=file_hash(local/'metadata.json')))
    write_json(root/'input_inventory.json',inventory)
    hashes={str(p.relative_to(source)):file_hash(p) for p in source.rglob("*") if p.is_file()}
    write_json(root/"source_checksums.json",hashes)
    (root/"logs").mkdir()
    common = """#!/usr/bin/env bash
#SBATCH --account=deltausers
#SBATCH --partition=delta
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
set -euo pipefail
campaign=$1
cd "$campaign/source"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec /home/habduls/.miniconda3/envs/rsed-cuda12/bin/python -m experiments.studies.ces_contamination.report_score_campaign ACTION --campaign "$campaign" --index "$SLURM_ARRAY_TASK_ID"
"""
    for action in ("pilot","worker"):
        (root/f"{action}.sbatch").write_text(common.replace("ACTION",action))
    (root/"report.sbatch").write_text("""#!/usr/bin/env bash
#SBATCH --account=deltausers
#SBATCH --partition=delta
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
campaign=$1
cd "$campaign/source"
export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/habduls/.miniconda3/envs/rsed-cuda12/bin/python -m experiments.studies.ces_contamination.report_score_campaign report --campaign "$campaign"
""")
    (root/'pilot_check.sbatch').write_text((root/'report.sbatch').read_text().replace('report --campaign','pilot-check --campaign'))
    write_json(root/"campaign_checksums.json",{p.name:file_hash(p) for p in (root/"plan.json",root/"source_checksums.json",root/'input_inventory.json',root/"pilot.sbatch",root/'pilot_check.sbatch',root/"worker.sbatch",root/"report.sbatch")})
    return plan


def read_plan(root):
    for name,h in json.loads((root/"campaign_checksums.json").read_text()).items():
        if file_hash(root/name)!=h:raise ValueError(f"campaign changed: {name}")
    for name,h in json.loads((root/"source_checksums.json").read_text()).items():
        if file_hash(root/"source"/name)!=h:raise ValueError(f"source changed: {name}")
    return json.loads((root/"plan.json").read_text())


def require_gpu():
    devices=jax.devices()
    if os.environ.get("SLURM_JOB_PARTITION")!="delta" or len(devices)!=1 or devices[0].platform!="gpu":
        raise RuntimeError(f"one delta GPU required: {devices}")
    jax.config.update("jax_enable_x64",True)
    jax.config.update("jax_default_matmul_precision","highest")
    print(json.dumps(dict(devices=[str(d) for d in devices])),flush=True)


def pilot(root,index):
    require_gpu()
    plan=read_plan(root)
    case=plan["pilot_cases"][index]
    group=next(g for g in groups(case["seed"],case["bank"],Path(plan["input_campaigns"])) if g["name"]==case["group"])
    source=Path(group["source"])
    cfg=json.loads((source/"metadata.json").read_text())["config"]
    model=create_model(cfg["model"])
    scorer=CESReportScorer(model.likelihood,model.prior)
    for replicate in plan["pilot_replicates"]:
        output=root/"pilot"/f"case_{index}"/f"replicate_{replicate}"
        evaluate(source,output,policy_ids=[case["policy"]],bank_powers=plan["pilot_bank_powers"],
                 replicate=replicate,trajectory_limit=plan["pilot_trajectory_count"],scorer=scorer)


def pilot_check(root):
    plan=read_plan(root)
    rows=[]
    for i,case in enumerate(plan["pilot_cases"]):
        results=[]
        for rep in plan["pilot_replicates"]:
            folder=root/"pilot"/f"case_{i}"/f"replicate_{rep}"
            if not (folder/"_SUCCESS").exists():raise ValueError(f"incomplete pilot: {folder}")
            verify_checksums(folder)
            with np.load(folder/"scores.npz") as a:results.append(a["log_scores"][0])
        means=[abs(float((r[-1]-r[-2]).mean())) for r in results]
        quantiles=[float(np.quantile(np.abs(r[-1]-r[-2]),.99)) for r in results]
        repeat=abs(float((results[0][-1]-results[1][-1]).mean()))
        repeat_p99=float(np.quantile(np.abs(results[0][-1]-results[1][-1]),.99))
        passed=max(means+[repeat]) <= plan["convergence"]["mean_absolute_change_nats"] and max(quantiles+[repeat_p99])<=plan["convergence"]["absolute_change_p99"]
        rows.append(dict(case=i,**case,nested_mean_changes=means,nested_absolute_p99=quantiles,replicate_mean_change=repeat,replicate_absolute_p99=repeat_p99,passed=passed))
    result=dict(passed=all(r["passed"] for r in rows),cases=rows)
    write_json(root/"pilot_validation.json",result)
    print(json.dumps(result,indent=2))
    return result


def converged(summary, plan):
    power=max(summary["bank_powers"])
    rows=[r for r in summary["rows"] if r["bank_size"]==2**power]
    return bool(rows) and all(abs(r.get("bank_change_mean_nats",float("inf")))<=plan["convergence"]["mean_absolute_change_nats"]
               and r.get("bank_change_absolute_p99",float("inf"))<=plan["convergence"]["absolute_change_p99"] for r in rows)


def worker(root,index):
    require_gpu()
    plan=read_plan(root)
    validation=json.loads((root/"pilot_validation.json").read_text())
    if not validation["passed"]:raise ValueError("quadrature pilot must pass before full evaluation")
    seed=plan["training_seeds"][index]
    scorer=None
    for bank in plan["evaluation_seeds"]:
        uniforms_cache={}
        for group in groups(seed,bank,Path(plan["input_campaigns"])):
            source=Path(group["source"])
            if scorer is None:
                cfg=json.loads((source/"metadata.json").read_text())["config"]
                model=create_model(cfg["model"])
                scorer=CESReportScorer(model.likelihood,model.prior)
            parent=root/"evaluations"/f"seed_{seed}"/f"bank_{bank}"/group["name"]
            if (parent/"_SUCCESS").exists():
                verify_checksums(parent)
                print(f"verified {parent}",flush=True)
                continue
            powers=list(plan["production_bank_powers"])
            while True:
                output=parent/f"power_{max(powers)}"
                if (output/"_SUCCESS").exists():
                    verify_checksums(output)
                    summary=json.loads((output/"summary.json").read_text())
                else:
                    if max(powers) not in uniforms_cache:
                        uniforms_cache[max(powers)]=uniform_bank(max(powers),normalizer_seed(bank))
                    summary=evaluate(source,output,policy_ids=group["policy_ids"],bank_powers=powers,
                                     scorer=scorer,uniforms=uniforms_cache[max(powers)])
                if converged(summary,plan):
                    write_json(parent/"selection.json",dict(selected=f"power_{max(powers)}",bank_powers=powers,converged=True))
                    mark_complete(parent,required=("selection.json",f"power_{max(powers)}/summary.json",f"power_{max(powers)}/checksums.json"))
                    break
                if max(powers)>=plan["max_bank_power"]:
                    write_json(parent/"normalization_unresolved.json",dict(bank_powers=powers,summary=str(output/"summary.json")))
                    raise RuntimeError(f"report normalization requires review: {output}")
                powers=[max(powers),max(powers)+2]


def report(root):
    plan=read_plan(root)
    cells={}; source_records=[]; parameters={}; prior_cells={}
    inventory={row['source']:row for row in json.loads((root/'input_inventory.json').read_text())}
    for seed in plan["training_seeds"]:
        for bank in plan["evaluation_seeds"]:
            for group in groups(seed,bank,Path(plan["input_campaigns"])):
                parent=root/"evaluations"/f"seed_{seed}"/f"bank_{bank}"/group["name"]
                if not (parent/"_SUCCESS").exists():raise ValueError(f"incomplete cell: {parent}")
                verify_checksums(parent)
                selected=json.loads((parent/"selection.json").read_text())["selected"]
                folder=parent/selected
                verify_checksums(folder)
                meta=json.loads((folder/"summary.json").read_text())
                expected=inventory[group['source']]
                if meta['source_metrics_sha256']!=expected['metrics_sha256'] or meta['source_metadata_sha256']!=expected['metadata_sha256']:
                    raise ValueError('input differs from the frozen inventory')
                if meta["num_trajectories"]!=4096 or meta["horizon"]!=10 or not converged(meta,plan):
                    raise ValueError("invalid final-report evaluation")
                with np.load(folder/"scores.npz") as a:
                    if json.loads(str(a["metadata_json"].item()))!=meta:raise ValueError("metadata mismatch")
                    theta=a["true_parameters"]
                    if bank in parameters:np.testing.assert_allclose(theta,parameters[bank],rtol=4*np.finfo(np.float64).eps,atol=0)
                    else:parameters[bank]=theta
                    for i,spec in enumerate(meta["report_specs"]):
                        name="nominal" if spec["policy_id"]=="nominal" else f"{spec['objective']}_{spec['policy_id']}"
                        key=(seed,bank,name)
                        if key in cells:raise ValueError("duplicate report cell")
                        cells[key]=a["log_scores"][i,-1]
                        if name=='nominal':prior_cells[seed,bank]=a['true_log_prior'][i]
                source_records.append(dict(path=str(folder),sha256=file_hash(folder/"scores.npz"),bank_power=max(meta["bank_powers"])))
    names=["nominal"]+[f"{o}_robust_0p{i}" for o in ("sibson","arimoto") for i in range(9,1,-1)]
    def cube(name):return np.asarray([[cells[s,b,name] for b in plan["evaluation_seeds"]] for s in plan["training_seeds"]])
    baseline=cube("nominal")
    prior=np.asarray([[prior_cells[s,b] for b in plan['evaluation_seeds']] for s in plan['training_seeds']])
    def interval(x):
        draws=crossed_bootstrap_means(x.mean(axis=2),num_draws=plan["bootstrap_draws"],seed=plan["bootstrap_seed"])["joint"]
        return np.quantile(draws,[.025,.975]).tolist()
    rows=[]
    for name in names:
        scores=cube(name);gain=scores-baseline
        rows.append(dict(report_id=name,expected_log_score=float(scores.mean()),log_score_interval_95=interval(scores),
                         gain_over_nominal=float(gain.mean()),gain_interval_95=interval(gain),
                         gain_over_unchanged_prior=float((scores-prior).mean()),prior_gain_interval_95=interval(scores-prior),
                         per_training_seed_scores=scores.mean(axis=(1,2)).tolist(),per_training_seed_gains=gain.mean(axis=(1,2)).tolist()))
    out=root/"reports"
    out.mkdir(exist_ok=False)
    write_json(out/"summary.json",dict(plan=plan,rows=rows,inputs=source_records,
                                      unchanged_prior=dict(expected_log_score=float(prior.mean()),interval_95=interval(prior)),
                                      interpretation="Absolute log density at the true parameter after the final experiment, in nats. Gains compare associated reports on each policy's own matched saved histories; they combine design and reporting effects."))
    lines=["# CES final-report log scores","","All entries use the original ten training seeds, ten evaluation seeds, and 4,096 saved trajectories per cell.","",
           "| Report | Expected log score (95% CI) | Gain over nominal (95% CI) |","|---|---:|---:|"]
    for r in rows:
        ci=r["log_score_interval_95"];gi=r["gain_interval_95"]
        lines.append(f"| {r['report_id']} | {r['expected_log_score']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {r['gain_over_nominal']:+.3f} [{gi[0]:.3f}, {gi[1]:.3f}] |")
    ci=interval(prior)
    lines.extend(['',f'Unchanged prior: {prior.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}] nats.',
                  '', 'Scores use the original coordinates rho, w1, w2, u, with w3=1-w1-w2. Each policy uses its associated report on its own saved histories: differences combine design and report effects. Intervals are pointwise, without adjustment for selecting alpha.'])
    (out/"RESULTS.md").write_text("\n".join(lines)+"\n")
    mark_complete(out,required=("summary.json","RESULTS.md"))
    print(out)


def submit(root):
    """One gated chain, compact arrays, at most six GPUs, delta only."""
    plan=read_plan(root)
    record=root/'submission.json'
    # Exclusive creation also records partial submissions if sbatch fails.
    with record.open('x') as stream:
        json.dump(dict(status='submitting',jobs=[]),stream)
    queue=subprocess.check_output(['squeue','-r','-u',getpass.getuser(),'-h','-o','%F|%b'],text=True)
    existing=sorted({line.split('|')[0].strip() for line in queue.splitlines() if 'gpu' in line.split('|')[-1]})
    jobs=[]
    def launch(stage, *, array=None, dependency=None):
        command=['sbatch','--parsable','--kill-on-invalid-dep=yes',f'--job-name=ces-log-{stage}',
                 f'--chdir={root}/source',f'--output={root}/logs/{stage}_%A_%a.out']
        if array:command.append(f'--array={array}')
        if dependency:command.append(f'--dependency={dependency}')
        command.extend([str(root/f'{stage}.sbatch'),str(root)])
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        if not job.isdigit():raise RuntimeError(f'unexpected sbatch response: {job}')
        jobs.append(dict(stage=stage,job_id=job,command=command))
        write_json(record,dict(status='submitting',existing_gpu_jobs=existing,jobs=jobs))
        return job
    pilot_job=launch('pilot',array=f"0-{len(plan['pilot_cases'])-1}%6",dependency='afterany:'+':'.join(existing) if existing else None)
    validation_job=launch('pilot_check',dependency=f'afterok:{pilot_job}')
    worker_job=launch('worker',array='0-9%6',dependency=f'afterok:{validation_job}')
    launch('report',dependency=f'afterok:{worker_job}')
    write_json(record,dict(status='submitted',existing_gpu_jobs=existing,jobs=jobs))
    print(record.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","submit","pilot","pilot-check","worker","report"))
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--remote-repository",type=Path,default=Path("/home/habduls/robust-sequential-design"))
    parser.add_argument("--index",type=int)
    args=parser.parse_args()
    root=args.campaign.resolve()
    if args.action=="prepare":prepare(root,args.repository,args.remote_repository)
    elif args.action=="submit":submit(root)
    elif args.action=="pilot":pilot(root,args.index)
    elif args.action=="pilot-check":
        if not pilot_check(root)["passed"]:raise RuntimeError("CES quadrature pilot failed; full campaign blocked")
    elif args.action=="worker":worker(root,args.index)
    else:report(root)


if __name__=="__main__":main()
