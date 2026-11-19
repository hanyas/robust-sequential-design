# Experiments

Run commands from the repository root in the project's Python environment
(`pip install -e ".[experiments]"`). Each study reproduces one part of the paper:

| Study | Paper result |
|---|---|
| [`studies/location_bias`](studies/location_bias/README.md) | Source localization under sensor calibration bias (Table `tab:localization-spce-cvar`) |
| [`studies/ces_contamination`](studies/ces_contamination/README.md) | Preference elicitation under extreme response style (Table `tab:ces-spce-cvar`) |
| [`studies/mechanisms`](studies/mechanisms/README.md) | Contamination-sensitivity, pointwise-gain and design-selection figures |

## Files

| File | Responsibility |
|---|---|
| `campaign.py` | Prepare, run and submit a study campaign from a frozen source snapshot |
| `train.py` | Train one configured policy |
| `evaluate.py` | Deploy saved policies under the true process and save pointwise sPCE on one evaluation bank |
| `report.py` | Mean sPCE, gain over nominal and oracle regret over training seeds and banks |
| `cvar.py` | Lower-tail (CVaR) sPCE of the same evaluations |
| `slurm.toml` | Cluster settings of campaigns |
| `shared/` | Study hooks and configuration, networks, provenance, artifact handling and statistics |
| `studies/<study>/` | `config.toml`, likelihoods and the study hooks in `study.py` |
| `paper/` | The paper's reports (`reports.py`) and oracle-regret tables (`tables.py`) |

Every stage takes `--study location_bias` or `--study ces_contamination` and reads
the study's `config.toml` unless `--config` is given.

## Campaigns

```bash
python -m experiments.campaign prepare --study location_bias --campaign CAMPAIGN_DIR
python -m experiments.campaign train --campaign CAMPAIGN_DIR
python -m experiments.campaign evaluate --campaign CAMPAIGN_DIR
python -m experiments.campaign report --campaign CAMPAIGN_DIR

# On Slurm: training workers, one evaluation task per training seed, then the report.
python -m experiments.campaign submit --campaign CAMPAIGN_DIR --dry-run
```

`prepare` copies the configuration, the cluster settings (`--slurm`) and the source
into the campaign, lists the training runs and writes the Slurm scripts; it starts
nothing. The alpha = 1 nominal and oracle policies are trained once and shared by
both objectives. Every later action checks the campaign's checksums and runs its
frozen source. Completed outputs are verified and skipped; partial outputs must be
inspected and removed before a retry. Prepare on the machine that runs the
campaign, since the scripts use absolute paths.

```text
CAMPAIGN_DIR/
    campaign.json  config.toml  checksums.json  source/  slurm/  logs/
    checkpoints/<seed>/{nominal,oracle,<objective>_alpha_<alpha>}/
    evaluations/<objective>/seed_<seed>/bank_<bank>/
    evaluations/control/<objective>/seed_<seed>/bank_<bank>/
    reports/<objective>/{mean,cvar}/
```

`evaluate --control` and `submit --control` add clean-control evaluations: the nominal
and robust policies deployed with the assumed model as the truth, where the nominal
policy is the oracle. They need every training complete, and the reports do not read
them. To run them on the paper policies, prepare a campaign and hard-link a merged
campaign's checkpoints into it, e.g.
`cp -al experiments/artifacts/location_bias/campaigns/bias_neg2/checkpoints CAMPAIGN_DIR/`.

## Single stages

```bash
python -m experiments.train --study location_bias --seed 101 --policy-id robust_0p6 \
    --output-dir CHECKPOINT_DIR/sibson_alpha_0p6
python -m experiments.evaluate --study location_bias --seed 101 \
    --checkpoint-dir CHECKPOINT_DIR \
    --evaluation-seed 10007 --split exploratory --output-dir EVALUATION_DIR
python -m experiments.report --study location_bias --evaluation-dir EVALUATION_DIR \
    --expected-seeds 101 --expected-banks 10007 --output-dir REPORT_DIR
```

`experiments.evaluate` deploys every configured policy (nominal, alpha 0.9 to 0.2 and
the oracle) from `CHECKPOINT_DIR/{nominal,oracle,<objective>_alpha_<alpha>}`; with
`--control`, it deploys the nominal and robust policies under the assumed model.
`experiments.cvar` takes the same inputs as `experiments.report`, one evaluation per
training seed and bank. Evaluations of one bank share the generating parameters,
observation noise and contrasts across policies; the reports pair them and refuse
mismatched recipes or banks.

## Paper results

```bash
python -m experiments.paper.reports
python -m experiments.paper.tables --paper-tables PATH_TO_PAPER/tables
```

The first writes the mean and lower-tail reports of every policy (nominal, alpha 0.9
to 0.2 and the oracle) for each study and objective to
`experiments/artifacts/paper/reports/`, checking the mean sPCE against the statistics
of the submitted tables (`experiments/artifacts/paper/submitted_table_statistics.json`).
The second turns alpha 0.8, 0.6, 0.4 and 0.2 of these reports into the oracle-regret
tables `localization.tex` and `ces.tex`, with `table_statistics.json`, in
`experiments/artifacts/paper/tables/`, and lists any displayed number that differs
from the given tables.

## Artifacts

`experiments/artifacts/` is excluded from Git. Each study's paper campaigns are merged
into one campaign in the layout above, `location_bias/campaigns/bias_neg2` and
`ces_contamination/campaigns/binary`: every policy from alpha 0.9 to 0.2 for ten
training seeds, evaluated on ten banks. Each merged campaign's `provenance.json` holds
the original campaigns' records (configurations, frozen sources, manifests, reports and
logs) and the record of the merge. The original clean-control evaluations were removed;
`--control` recreates them from the checkpoints. Runs record their resolved configuration,
source and dependency versions, seed conventions, output checksums and a `_SUCCESS`
marker; incomplete attempts have no marker. Each evaluation stores `metrics.npz` with
pointwise scores, so reports can be regenerated without repeating evaluation.
