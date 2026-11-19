# Mechanistic figures

Only the three accepted figure families are retained. Source code lives here; matching data and rendered figures live under `experiments/artifacts/robustness_mechanisms/`. Each family has its own `config.json`, `model.py`, and `plot.py`. The shared `render.py` builds TikZ previews in temporary directories and removes LaTeX intermediates automatically.

| Folder | Figure | Outputs |
|---|---|---|
| `contamination_sensitivity/` | Figure 1: location and variance contamination | `contamination_sensitivity.pdf/png`, six paper CSVs, two row TikZ files |
| `pointwise_gain/` | Figure 2: Sibson and Arimoto pointwise gains | `pointwise_gain.pdf/png`, paper CSV and TikZ |
| `design_selection/` | Accepted diagnostic-design example | `progression.pdf/png`, `spectrum.pdf/png`, one shared values CSV |

## Generate figures

From the repository root:

```sh
python3 -m experiments.studies.robustness_mechanisms.contamination_sensitivity.plot
python3 -m experiments.studies.robustness_mechanisms.pointwise_gain.plot
python3 -m experiments.studies.robustness_mechanisms.design_selection.plot
```

The default commands render the saved figure data. Add `--recompute` to regenerate the numerical tables and checks from the configuration. Use `--output PATH` for another destination; missing data are computed automatically. The commands do not rerun a parameter search or write to the paper directory.

Dependencies: NumPy, SciPy, Matplotlib, `pdflatex` with PGFPlots/standalone, and Poppler (`pdftoppm`). On constrained hosts use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and `MPLCONFIGDIR=/tmp/robustness-mechanisms-matplotlib`.

## Current settings and provenance

- Figure 1: b=rho=N(0,1); contamination weight 0.25; alpha=0.2,0.5,0.8. Location varies from 0 to 10 at variance 1. Variance varies from 1 to 25 at location 6. Scores and report TV use the original wide theta grid, [-54,66] with 240001 points. Density display samples retain the exact original downsampling.
- Figure 2: binary prior 0.9; alpha=0.2,0.5,0.8. The shared posterior grid contains exactly 100 adaptively selected points. Reference probability, labels, axis buffers and legends match the paper.
- Design selection: two common states with probability 0.375 each and eight rare states with probability 0.03125 each. The ten fixed tests identify the exact state or return one unresolved outcome. Their success-rate table is in `design_selection/config.json`. These rates were selected to construct an illustrative design-preference example; the retired search is not needed to regenerate it. This figure does not measure downstream regret or a misspecification advantage.

Figure 1 and Figure 2's CSV and TikZ assets were copied byte-for-byte from the current `aistats2027/figures` directory. Fresh numerical calculations match those tables within 5e-14. The three `.tex` style sources retain the paper's current formatting; they are exported as `.tikz` for use in the paper, where CSV paths remain `figures/...`. Changing a scientific configuration may also require updating its fixed TikZ labels and axis limits.

The design progression retains its 91-point alpha grid, markers every 0.1, light shading above Arimoto, and dark shading below Sibson. The spectrum has nine panels, alpha=0.1 through 0.9. Their accepted numerical values and selected designs reproduce exactly.

The old broad campaigns, exploratory examples, parameter searches, alternative state counts, source snapshots, and superseded exports have been removed. No retained generator depends on them. The paper's existing files are unchanged.

## Checks

```sh
OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/test_robustness_mechanisms.py -q
```

The focused checks cover clean controls, analytic TV, bounded score response, independent integration, pointwise-gain identities, the 100-point budget, the complete design-selection spectrum, the Shannon limit, uninformative tests and the uniform-prior identity. Each figure folder also has a compact `validation.json` from its numerical calculations.
