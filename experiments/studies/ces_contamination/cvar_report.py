"""Lower-tail sPCE for saved robust CES evaluations; no new rollouts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import file_hash, mark_complete, write_json
from experiments.shared.statistics import crossed_bootstrap_lower_tail, crossed_bootstrap_means
from experiments.report import collect_evaluations
from experiments.shared.study import load_study

SEEDS = [101,103,107,109,113,127,131,137,139,149]
BANKS = [10007,10009,10037,10039,10061,10067,10069,10079,10091,10093]
POLICIES = ["nominal", *[f"robust_0p{i}" for i in range(9,1,-1)], "oracle"]
FRACTIONS = [.05,.10,.20]


def input_directories(campaigns, objective="sibson"):
    """Saved evaluation directories of the paper's training-seed by evaluation-bank grid.

    Args:
        campaigns
            Campaign root.
        objective
            ``sibson`` or ``arimoto``.

    Returns:
        Iterator[Path]
            One directory per training seed, bank and contributing campaign.
    """
    if objective not in ("sibson", "arimoto"):
        raise ValueError("objective must be sibson or arimoto")
    for seed in SEEDS:
        original = "binary_sibson_20261004" if seed in SEEDS[:5] else "binary_sibson_replication_20261004"
        for bank in BANKS:
            names = (original, "binary_full_spectrum_20261004") if objective == "sibson" else ("binary_full_spectrum_20261004",)
            for name in names:
                yield campaigns/name/"evaluations"/objective/"binary"/f"seed_{seed}"/f"bank_{bank}"


def interval(values):
    """Pointwise 95% percentile interval along the first axis.

    Args:
        values
            Bootstrap draws.

    Returns:
        list
            The 2.5% and 97.5% quantiles.
    """
    return np.quantile(values,[.025,.975],axis=0).tolist()


def label(policy, objective="sibson"):
    """Display label of a policy.

    Args:
        policy
            Policy identifier.
        objective
            Objective named in robust-policy labels.

    Returns:
        str
            ``Nominal``, ``Oracle``, or the objective and alpha.
    """
    return policy.capitalize() if policy in ("nominal","oracle") else f"{objective.capitalize()}, alpha={policy.removeprefix('robust_').replace('p','.')}"


def analyze(campaigns, output, *, objective="sibson", mean_reference=None, draws=8192, bootstrap_seed=90871):
    """Compute lower-tail CVaR and mean sPCE with crossed-bootstrap intervals, and write the report.

    Args:
        campaigns
            Campaign root with the saved evaluations.
        output
            New report directory.
        objective
            ``sibson`` or ``arimoto``.
        mean_reference
            Optional table statistics whose mean sPCE the saved scores must reproduce.
        draws
            Number of bootstrap replicates.
        bootstrap_seed
            Random seed for the bootstrap.

    Returns:
        list[dict]
            Per-policy summary rows.
    """
    if output.exists():
        raise FileExistsError(output)
    directories=list(input_directories(campaigns,objective))
    missing=[str(d) for d in directories if not (d/"_SUCCESS").is_file()]
    if missing:
        raise ValueError(f"missing saved evaluation bundles: {missing}")
    output.mkdir(parents=True)
    plan=dict(benchmark="ces",objective=objective,condition="binary",training_seeds=SEEDS,evaluation_seeds=BANKS,
              policy_ids=POLICIES,tail_fractions=FRACTIONS,primary_tail_fraction=.1,
              num_trajectories_per_cell=4096,num_spce_samples=262144,horizon=10,
              bootstrap_draws=draws,bootstrap_seed=bootstrap_seed,
              estimand="For each trained policy, pool all evaluation banks and average the lowest tail fraction of trajectory sPCE scores; then average equally across training seeds.",
              intervals="Pointwise 95% percentile crossed bootstrap over training seeds and shared evaluation banks; pooled tail membership is recomputed within every resample. The same resampling indices pair all policies and tail levels.",
              scope=f"True-model finite-contrast sPCE on saved binary-response CES trajectories. {objective.capitalize()} alpha 0.9 through 0.2, nominal and learned true-model oracle. Alpha 0.1 excluded for incomplete training seeds. No new likelihood evaluations or simulations.",
              selection="Exploratory alpha sweep; intervals are not adjusted for selecting alpha or for multiple comparisons.")
    write_json(output/"plan.json",plan)
    print(f"Validating {len(directories)} saved evaluation bundles",flush=True)
    cells,config,inputs=collect_evaluations(load_study("ces_contamination"),directories)
    expected={("binary",s,b) for s in SEEDS for b in BANKS}
    if set(cells)!=expected:
        raise ValueError("incomplete or extra training/evaluation grid")
    if config["objective"]!=objective or config["num_trajectories"]!=4096 or config["num_spce_samples"]!=262144:
        raise ValueError("unexpected evaluation recipe")
    if config["training"]["num_time_steps"]!=10 or config["training"]["num_learning_epochs"]!=5000:
        raise ValueError("unexpected training budget or horizon")
    for key,cell in cells.items():
        if not set(POLICIES)<=set(cell):
            raise ValueError(f"missing policy in {key}")
    scores=np.asarray([[[cells["binary",s,b][p]["scores"] for b in BANKS] for s in SEEDS] for p in POLICIES])
    if scores.shape!=(len(POLICIES),10,10,4096):
        raise ValueError("unexpected saved score shape")
    reference_record=None
    if mean_reference is not None:
        reference=json.loads(mean_reference.read_text())
        for i,p in enumerate(POLICIES):
            row=next(r for r in reference["rows"] if r["benchmark"]=="ces" and r["objective"]==objective and r["policy_id"]==p)
            np.testing.assert_allclose(scores[i].mean(),row["spce_mean"],rtol=0,atol=1e-12)
        reference_record=dict(path=str(mean_reference.resolve()),sha256=file_hash(mean_reference),mean_agreement_atol=1e-12)
    np.savez_compressed(output/"pointwise_scores.npz",spce_utilities=scores,policy_id=POLICIES,
                        training_seeds=SEEDS,evaluation_seeds=BANKS)
    write_json(output/"inputs.json",dict(configuration=config,cohorts=inputs,mean_reference=reference_record))
    # Snapshot only the analysis sources; the compact score cube also permits
    # independent recomputation without loading multi-gigabyte trajectory bundles.
    source=output/"analysis_source"
    source.mkdir()
    import experiments.shared.statistics as statistics
    import experiments.report as original_report
    sources=[Path(__file__),Path(statistics.__file__),Path(original_report.__file__)]
    for path in sources:
        (source/path.name).write_bytes(path.read_bytes())
    write_json(output/"source_checksums.json",{p.name:file_hash(p) for p in source.iterdir()})
    estimates=[];per_seed=[];tail_draws=[];mean_draws=[]
    start=time.monotonic()
    for p,v in zip(POLICIES,scores,strict=True):
        result=crossed_bootstrap_lower_tail(v,FRACTIONS,num_draws=draws,seed=bootstrap_seed)
        estimates.append(result["estimate"])
        per_seed.append(result["per_training_seed"])
        tail_draws.append(result["joint"])
        mean_draws.append(crossed_bootstrap_means(v.mean(axis=2),num_draws=draws,seed=bootstrap_seed)["joint"])
        print(json.dumps(dict(policy=p,mean_spce=float(v.mean()),cvar=result["estimate"].tolist(),elapsed_seconds=time.monotonic()-start)),flush=True)
    estimates,per_seed,tail_draws,mean_draws=map(np.asarray,(estimates,per_seed,tail_draws,mean_draws))
    np.savez_compressed(output/"bootstrap.npz",tail_draws=tail_draws,mean_draws=mean_draws,
                        policy_id=POLICIES,tail_fractions=FRACTIONS,per_training_seed_cvar=per_seed)
    rows=[]
    for i,p in enumerate(POLICIES):
        mean=scores[i].mean(); mean_gain=mean-scores[0].mean()
        seed_means=scores[i].mean(axis=(1,2))
        tails=[]
        for j,t in enumerate(FRACTIONS):
            gain=estimates[i,j]-estimates[0,j]
            gains=tail_draws[i,:,j]-tail_draws[0,:,j]
            tails.append(dict(tail_fraction=t,cvar_nats=float(estimates[i,j]),cvar_interval_95=interval(tail_draws[i,:,j]),
                              gain_over_nominal_nats=float(gain),gain_interval_95=interval(gains),
                              per_training_seed_cvar=per_seed[i,:,j].tolist(),
                              per_training_seed_gains=(per_seed[i,:,j]-per_seed[0,:,j]).tolist(),
                              positive_training_seeds=int(np.sum(per_seed[i,:,j]>per_seed[0,:,j]))))
        rows.append(dict(policy_id=p,alpha=1. if p in ("nominal","oracle") else float(p.removeprefix("robust_").replace("p",".")),
                         mean_spce_nats=float(mean),mean_interval_95=interval(mean_draws[i]),
                         mean_gain_nats=float(mean_gain),mean_gain_interval_95=interval(mean_draws[i]-mean_draws[0]),
                         per_training_seed_mean_spce=seed_means.tolist(),tails=tails))
    write_json(output/"summary.json",dict(plan=plan,rows=rows,source_count=len(inputs),mean_reference=reference_record))
    def fmt(x,ci):return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    lines=[f"# {objective.capitalize()} CES: lower-tail sPCE","",
           "Ten training seeds, ten shared evaluation seeds, 4,096 trajectories per cell; true binary responses under a nominal continuous-response model. "
           "Higher scores and positive differences are better. Brackets are pointwise paired 95% crossed-bootstrap intervals.","",
           "CVaR pools 40,960 scores within each trained policy before averaging its lower tail, then averages over training seeds. "
           f"Tail membership is recomputed in all {draws:,} bootstrap resamples. Alpha selection is exploratory.","",
           "## Primary result: lowest 10%","",
           "| Policy | Mean sPCE | Lower-tail CVaR (10%) | CVaR gain over nominal | Positive training seeds |",
           "|---|---:|---:|---:|---:|"]
    for r in rows:
        t=r["tails"][1]
        gain="—" if r["policy_id"]=="nominal" else fmt(t["gain_over_nominal_nats"],t["gain_interval_95"])
        positive="—" if r["policy_id"]=="nominal" else f"{t['positive_training_seeds']}/10"
        lines.append(f"| {label(r['policy_id'],objective)} | {fmt(r['mean_spce_nats'],r['mean_interval_95'])} | {fmt(t['cvar_nats'],t['cvar_interval_95'])} | {gain} | {positive} |")
    lines += ["","## Tail-fraction sensitivity: gain over nominal","",
              "| Policy | Lowest 5% | Lowest 10% | Lowest 20% |","|---|---:|---:|---:|"]
    for r in rows[1:]:
        lines.append("| "+label(r["policy_id"],objective)+" | "+" | ".join(fmt(t["gain_over_nominal_nats"],t["gain_interval_95"]) for t in r["tails"])+" |")
    lines += ["","The tails are selected separately for each policy. Reported differences subtract policy CVaRs; they are not the CVaR of paired trajectory differences. "
              "Negative sPCE values are retained. The oracle is a learned true-model policy, not a certified tail-optimal policy.","",
              "Reproduce from the repository root:","","```sh",
              "python -m experiments.studies.ces_contamination.cvar_report \\",
              f"  --objective {objective} \\",
              f"  --campaigns-root {campaigns} \\",
              f"  --output-dir /tmp/ces_{objective}_cvar_reproduction"+(f" \\\n  --mean-reference {mean_reference}" if mean_reference else ""),
              "```",""]
    (output/"RESULTS.md").write_text("\n".join(lines))
    required=("plan.json","inputs.json","pointwise_scores.npz","bootstrap.npz","summary.json","RESULTS.md","source_checksums.json",
              *[f"analysis_source/{p.name}" for p in sources])
    mark_complete(output,required=required)
    print(output/"RESULTS.md",flush=True)
    return rows


def main():
    """Write the CES lower-tail report for one objective."""
    root=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective",choices=("sibson","arimoto"),default="sibson")
    parser.add_argument("--campaigns-root",type=Path,default=root/"experiments/artifacts/ces_contamination/campaigns")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--mean-reference",type=Path,default=root/"experiments/artifacts/paper_results/table_statistics.json")
    parser.add_argument("--bootstrap-draws",type=int,default=8192)
    parser.add_argument("--bootstrap-seed",type=int,default=90871)
    args=parser.parse_args()
    analyze(args.campaigns_root,args.output_dir,objective=args.objective,mean_reference=args.mean_reference,
            draws=args.bootstrap_draws,bootstrap_seed=args.bootstrap_seed)


if __name__=="__main__":
    main()
