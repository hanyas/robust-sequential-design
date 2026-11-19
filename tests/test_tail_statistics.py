"""Tail aggregation and exact crossed bootstrap against explicit resampling."""

import numpy as np
import pytest

from experiments.shared.statistics import (
    crossed_bootstrap_lower_tail, crossed_bootstrap_means, pooled_lower_tail_mean,
)


def reference_tail(values, fraction):
    values = np.sort(np.asarray(values).ravel())
    size = fraction*len(values)
    whole = int(np.floor(size))
    total = values[:whole].sum()
    if whole < len(values):
        total += (size-whole)*values[whole]
    return total/size


def test_fractional_boundary_ties_negative_scores_and_empty_bank_weights():
    values = np.array([[-3., -3., 2., 4.], [-20., 0., 0., 8.], [2., 2., 2., 2.]])
    fractions = [.01, .1, .25, .5, 1.]
    counts = np.array([[1,1,1],[0,0,3],[2,1,0],[0,1,0]])
    expected = [[reference_tail(np.repeat(values, c, axis=0), t) for t in fractions] for c in counts]
    np.testing.assert_allclose(pooled_lower_tail_mean(values, fractions, bank_counts=counts), expected, atol=1e-13)


def test_crossed_tail_bootstrap_matches_explicit_resampling():
    values = np.random.default_rng(18).normal(size=(4,3,7))
    fractions = [.1,.2,.5,1.]
    draws, seed = 129, 23
    rng = np.random.default_rng(seed)
    rows = rng.integers(4, size=(draws,4))
    columns = rng.integers(3, size=(draws,3))
    expected = np.asarray([[np.mean([reference_tail(values[s, columns[d]], t) for s in rows[d]])
                            for t in fractions] for d in range(draws)])
    actual = crossed_bootstrap_lower_tail(values, fractions, num_draws=draws, seed=seed)
    np.testing.assert_allclose(actual["joint"], expected, atol=2e-15)
    mean_draws = crossed_bootstrap_means(values.mean(axis=2), num_draws=draws, seed=seed)
    np.testing.assert_allclose(actual["joint"][:, -1], mean_draws["joint"], atol=2e-15)


def test_paired_shift_and_training_variation_are_preserved():
    values = np.broadcast_to(np.arange(4.)[:, None, None], (4,3,8))
    baseline = crossed_bootstrap_lower_tail(values, [.1,.2], num_draws=100, seed=20)
    shifted = crossed_bootstrap_lower_tail(values+.7, [.1,.2], num_draws=100, seed=20)
    np.testing.assert_allclose(shifted["joint"]-baseline["joint"], .7, atol=2e-15)
    assert baseline["joint"][:, 0].std() > .1
    np.testing.assert_allclose(baseline["estimate"], values.mean())


def test_pooling_banks_differs_from_averaging_bank_tails():
    values = np.array([[0., 0., 0., 0.], [10., 10., 10., 10.]])
    np.testing.assert_allclose(pooled_lower_tail_mean(values, [.25]), 0.)
    assert np.mean([reference_tail(v, .25) for v in values]) == 5.


@pytest.mark.parametrize("fractions", [[0.],[-.1],[1.01],[np.nan],[]])
def test_invalid_tail_fractions_are_rejected(fractions):
    with pytest.raises(ValueError, match="tail fractions"):
        pooled_lower_tail_mean(np.ones((2,4)), fractions)


@pytest.mark.parametrize("counts", [[[0,0]],[[-1,2]],[[.5,1]],[[1,np.nan]]])
def test_invalid_bank_weights_are_rejected(counts):
    with pytest.raises(ValueError, match="bank counts"):
        pooled_lower_tail_mean(np.ones((2,4)), [.1], bank_counts=counts)


def test_duplicate_score_tolerance_accepts_roundoff_but_not_changed_results():
    from experiments.studies.location_calibration_bias.report import _same_saved_scores
    scores=np.array([-1.,0.,4.,12.])
    assert _same_saved_scores(scores,scores+np.finfo(np.float64).eps)
    assert not _same_saved_scores(scores,scores+1e-10)
    assert not _same_saved_scores(scores,scores[:,None])


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
def test_tail_report_uses_the_selected_objective_for_every_input(objective):
    from pathlib import Path
    from experiments.studies.location_calibration_bias.cvar_report import input_directories, label
    paths=list(input_directories(Path("/campaigns"),objective))
    assert len(paths)==300 and len(set(paths))==300
    assert all(f"/evaluations/main/{objective}/" in str(p) for p in paths)
    assert label("robust_0p4",objective)==f"{objective.capitalize()}, alpha=0.4"


@pytest.mark.parametrize("objective,count", [("sibson",200),("arimoto",100)])
def test_ces_tail_report_selects_binary_cohorts_and_complete_alpha_sources(objective,count):
    from pathlib import Path
    from experiments.studies.ces_contamination.cvar_report import input_directories
    paths=list(input_directories(Path("/campaigns"),objective))
    assert len(paths)==len(set(paths))==count
    assert all(f"/evaluations/{objective}/binary/" in str(p) for p in paths)
    assert len([p for p in paths if 'binary_full_spectrum_20261004' in p.parts])==100
    if objective=="sibson":
        assert len([p for p in paths if 'binary_sibson_20261004' in p.parts])==50
        assert len([p for p in paths if 'binary_sibson_replication_20261004' in p.parts])==50
