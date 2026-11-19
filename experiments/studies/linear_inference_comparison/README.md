# Linear inference comparison

This study retains the policy-gradient algorithm. All policies share the same
nominal physical model and architecture; only their training belief updater
changes. Monitoring uses exact Kalman inference. The original 45-task sweep is
backend-major: one Kalman setting, five IBIS particle counts, and three additional
IBIS move counts, each with five training seeds. The default move setting is not
duplicated.

`config.toml` keeps the training sweep, inference controls, policy architecture,
and deployment evaluation in separate sections. This study has no critic.

```bash
python -m experiments.plan --study linear_inference_comparison --campaign paper-v2 \
  --output experiments/artifacts/linear_inference_comparison/paper-v2/manifest.json
python -m experiments.studies.linear_inference_comparison.evaluate \
  --checkpoint-root experiments/artifacts/linear_inference_comparison/paper-v2/checkpoints \
  --output-dir experiments/artifacts/linear_inference_comparison/paper-v2/evaluations/matched
python -m experiments.studies.linear_inference_comparison.report \
  --evaluation-dir experiments/artifacts/linear_inference_comparison/paper-v2/evaluations/matched \
  --output-dir experiments/artifacts/linear_inference_comparison/paper-v2/reports/matched
```

Deployment uses deterministic policy actions, the true nominal linear-Gaussian
likelihood, and common generating parameters and contrast samples across all
policies. Reports retain individual training seeds and attach paired trajectory
bootstrap intervals conditional on the trained policies and shared contrast
bank. They do not treat trajectories as independent training replications.
