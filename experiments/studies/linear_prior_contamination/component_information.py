"""Compare component-conditioned information using saved terminal audit scores."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.studies.linear_prior_contamination.audit_information import FAMILIES


def component_bootstrap(sums, counts, training_indices, evaluation_indices):
    """Resample actors and banks, retaining actual component sample counts.

    Args:
        sums: np.ndarray
            Score sums with axes (family, actor, bank, component, metric).
        counts: np.ndarray
            Shared sample counts with axes (actor, bank, component).
        training_indices: np.ndarray
            Paired actor indices, shape (bootstrap draws, actors).
        evaluation_indices: np.ndarray
            Paired bank indices, shape (bootstrap draws, banks).

    Returns:
        dict[str, np.ndarray]
            Family means with axes (draw, family, component, metric).
            ``joint`` resamples both axes. ``training`` and ``evaluation``
            resample only that axis as conditional sensitivity checks; their
            variances are not an additive variance decomposition.
    """
    sums, counts = np.asarray(sums, dtype=np.float64), np.asarray(counts)
    if sums.ndim != 5 or sums.shape[1:4] != counts.shape or np.any(counts < 0):
        raise ValueError("incompatible component sum and count arrays")
    actors, banks, _ = counts.shape
    draws = len(training_indices)
    if training_indices.shape != (draws, actors) or evaluation_indices.shape != (draws, banks):
        raise ValueError("each draw must retain the actor and bank sample sizes")
    if not np.isfinite(sums).all() or not np.isfinite(counts).all():
        raise ValueError("component sums and counts must be finite")
    multiplicities = (evaluation_indices[:, :, None] == np.arange(banks)).sum(axis=1)
    numerator = np.einsum("db,fsbcm->dfscm", multiplicities, sums)
    denominator = np.einsum("db,sbc->dsc", multiplicities, counts)
    if np.any(denominator <= 0):
        raise ValueError("every resampled actor must contain both components")
    resampled = numerator / denominator[:, None, :, :, None]
    actor_means = sums.sum(axis=2) / counts.sum(axis=1)[None, :, :, None]
    return {
        "joint": np.take_along_axis(resampled, training_indices[:, None, :, None, None], axis=2).mean(axis=2),
        "training": actor_means[:, training_indices].mean(axis=2).swapaxes(0, 1),
        "evaluation": resampled.mean(axis=2),
    }


def plot_seed_differences(output, training_seeds, differences, comparisons):
    """Plot both component differences in the original training-seed order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(training_seeds))
    values = differences[..., 0]
    limits = min(0, values.min()), max(0, values.max())
    padding = 0.10 * max(limits[1] - limits[0], 0.01)
    for index, family in enumerate(FAMILIES[1:3]):
        alpha = family.rsplit("-", 1)[-1]
        figure, ax = plt.subplots(figsize=(14, 5.5), layout="constrained")
        ax.axhline(0, color="#444444", linewidth=1.0)
        for seed_index in range(len(x)):
            ax.plot(
                [x[seed_index] - 0.12, x[seed_index] + 0.12],
                values[index, seed_index],
                color="#b9c1ca",
                linewidth=1.0,
                zorder=1,
            )
        ax.scatter(x - 0.12, values[index, :, 0], label="Nominal component", c="#2166ac", marker="o", s=42, zorder=2)
        ax.scatter(
            x + 0.12, values[index, :, 1], label="Contaminant component", c="#d6604d", marker="D", s=42, zorder=2
        )
        ax.set_xticks(x, training_seeds, rotation=45)
        ax.set_ylim(limits[0] - padding, limits[1] + padding)
        ax.set_xlabel("Matched training seed", fontsize=11)
        ax.set_ylabel("Mean terminal information: robust − nominal (nats)", fontsize=11)
        result = comparisons[family]["U"]["contaminant"]
        ax.set_title(
            f"Sibson α = {alpha} | Contaminant trajectories improve in {result['positive_seeds']}/25 actors\n"
            "Wide prior, weight 0.25 · deterministic 50-step histories · same full-mixture score for both components",
            fontsize=12,
            pad=15,
        )
        ax.legend(loc="lower left", framealpha=0.95)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        for extension in ("png", "svg"):
            figure.savefig(output / f"paired-seeds-alpha-{alpha}.{extension}", dpi=180)
        plt.close(figure)


def evaluate(audit: Path, output: Path):
    """Summarize the matched component comparisons without rescoring histories."""
    assert (audit / "_SUCCESS").is_file()
    verify_checksums(audit)
    manifest = json.loads((audit / "manifest.json").read_text())
    original = json.loads((audit / "summary.json").read_text())
    seeds, banks = manifest["training_seeds"], manifest["evaluation_seeds"]
    assert manifest["contamination_weight"] == 0.25 and manifest["horizon"] == 50
    assert len(seeds) == 25 and banks == list(range(1337, 1347))
    sums = np.empty((4, 25, 10, 2, 2))
    counts = np.empty((25, 10, 2), dtype=np.int64)
    reference_labels = None
    rows = []
    for f, family in enumerate(FAMILIES):
        for s, seed in enumerate(seeds):
            with np.load(audit / "trajectories" / family / f"train-{seed}.npz") as data:
                table = data["table"].reshape(10, 4096)
            assert np.all(table["family"] == family) and np.all(table["training_seed"] == seed)
            np.testing.assert_array_equal(
                table["evaluation_seed"], np.broadcast_to(np.array(banks)[:, None], (10, 4096))
            )
            labels = table["component"]
            np.testing.assert_array_equal(labels, table["theta"][..., 2] < 0)
            if reference_labels is None:
                reference_labels = labels.copy()
            np.testing.assert_array_equal(labels, reference_labels)
            for component in (0, 1):
                mask = labels == component
                bank_counts = mask.sum(axis=1)
                if f == 0:
                    counts[s, :, component] = bank_counts
                else:
                    np.testing.assert_array_equal(bank_counts, counts[s, :, component])
                for metric, key in enumerate(("U", "i")):
                    sums[f, s, :, component, metric] = (table[key] * mask).sum(axis=1)
                rows.append(
                    dict(
                        family=family,
                        training_seed=seed,
                        component=component,
                        trajectory_count=int(bank_counts.sum()),
                        mean_U=float(sums[f, s, :, component, 0].sum() / bank_counts.sum()),
                        mean_i=float(sums[f, s, :, component, 1].sum() / bank_counts.sum()),
                    )
                )
    actor_means = sums.sum(axis=2) / counts.sum(axis=1)[None, :, :, None]
    with np.load(audit / "bootstrap_plan.npz") as plan:
        training_indices, evaluation_indices = plan["training_indices"], plan["evaluation_indices"]
    assert training_indices.shape == (8192, 25) and evaluation_indices.shape == (8192, 10)
    bootstrap = component_bootstrap(sums, counts, training_indices, evaluation_indices)
    differences = actor_means[1:3] - actor_means[0]
    comparisons = {}
    for f, family in enumerate(FAMILIES[1:3], start=1):
        comparisons[family] = {}
        for metric, key in enumerate(("U", "i")):
            comparisons[family][key] = {}
            for c, component in enumerate(("nominal", "contaminant")):
                values = differences[f - 1, :, c, metric]
                draws = {name: data[:, f, c, metric] - data[:, 0, c, metric] for name, data in bootstrap.items()}
                comparisons[family][key][component] = dict(
                    mean=float(values.mean()),
                    median=float(np.median(values)),
                    interval=np.quantile(draws["joint"], [0.025, 0.975]).tolist(),
                    positive_seeds=int(np.sum(values > 0)),
                    negative_seeds=int(np.sum(values < 0)),
                    minimum=float(values.min()),
                    maximum=float(values.max()),
                    bootstrap_se={name: float(np.std(sample, ddof=1)) for name, sample in draws.items()},
                )
    empirical_weights = counts.sum(axis=1) / counts.sum(axis=(1, 2))[:, None]
    accounting = {}
    for f, family in enumerate(FAMILIES[1:3]):
        observed = original["comparisons"][family]["mean_U"]["mean"]
        empirical = np.sum(differences[f, :, :, 0] * empirical_weights, axis=1).mean()
        theoretical = differences[f, :, :, 0].mean(axis=0) @ np.array([0.75, 0.25])
        np.testing.assert_allclose(empirical, observed, atol=1e-12, rtol=1e-12)
        accounting[family] = dict(
            evaluation_01_mean_U_difference=observed,
            reconstructed_at_weight_025=float(theoretical),
            reconstructed_at_empirical_weights=float(empirical),
            theoretical_minus_observed=float(theoretical - observed),
        )
    for f, family in enumerate(FAMILIES):
        np.testing.assert_allclose(
            actor_means[f, :, :, 0].mean(axis=0),
            original["families"][family]["component_conditional_mean_U"],
            atol=1e-12,
        )
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        source_audit=str(audit),
        source_checksums_sha256=file_hash(audit / "checksums.json"),
        source_manifest_sha256=file_hash(audit / "manifest.json"),
        bootstrap_plan_sha256=file_hash(audit / "bootstrap_plan.npz"),
        script_sha256=file_hash(Path(__file__)),
        training_seeds=seeds,
        evaluation_seeds=banks,
        bootstrap_draws=8192,
        contamination_weight=0.25,
        evaluation_horizon=50,
        labels="Stored Evaluation 01 labels, originally reconstructed from generating theta[2] < 0.",
        bootstrap="Resample matched actors and shared banks; divide resampled score sums by resampled component counts.",
        empirical_contaminant_fraction=float(empirical_weights[:, 1].mean()),
        component_counts_per_actor=counts.sum(axis=1).tolist(),
    )
    write_json(output / "manifest.json", metadata)
    summary = dict(
        comparisons=comparisons,
        mixture_accounting=accounting,
        families={
            family: dict(
                mean_U=actor_means[f, :, :, 0].mean(axis=0).tolist(),
                mean_i=actor_means[f, :, :, 1].mean(axis=0).tolist(),
            )
            for f, family in enumerate(FAMILIES)
        },
    )
    write_json(output / "summary.json", summary)
    with (output / "actors.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paired_rows = [
        dict(
            family=family,
            training_seed=seed,
            component=c,
            delta_U=float(differences[f, s, c, 0]),
            delta_i=float(differences[f, s, c, 1]),
        )
        for f, family in enumerate(FAMILIES[1:3])
        for s, seed in enumerate(seeds)
        for c in (0, 1)
    ]
    with (output / "paired_seeds.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    np.savez_compressed(
        output / "bank_statistics.npz",
        sums=sums,
        counts=counts,
        families=np.asarray(FAMILIES),
        metrics=np.array(["U", "i"]),
        training_seeds=seeds,
        evaluation_seeds=banks,
    )
    np.savez_compressed(output / "bootstrap_statistics.npz", **bootstrap)
    plot_seed_differences(output, seeds, differences, comparisons)
    (output / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    mark_complete(output, required=tuple(path.name for path in sorted(output.iterdir()) if path.is_file()))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.audit.resolve(), args.output.resolve())
