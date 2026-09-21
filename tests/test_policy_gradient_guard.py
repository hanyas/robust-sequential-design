"""Near-one handling for the BA-MDP policy-gradient objective."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import pytest
from jax import random


class _ReachedSmc(RuntimeError):
    """Stop a policy-gradient test after observing the alpha sent to SMC."""


def _alpha_passed_to_smc(monkeypatch: pytest.MonkeyPatch, alpha: float) -> float:
    module = importlib.import_module("robayesed.bamdp.policy_gradient")
    captured: list[float] = []

    monkeypatch.setattr(module.nnx, "Optimizer", lambda *args, **kwargs: object())

    def capture_alpha(**kwargs: Any) -> None:
        captured.append(kwargs["alpha"])
        raise _ReachedSmc

    monkeypatch.setattr(module, "smc_for_bamdp", capture_alpha)
    with pytest.raises(_ReachedSmc):
        module.policy_gradient(
            rng_key=random.PRNGKey(0),
            policy=None,
            dynamics=None,
            reward_fn=None,
            alpha=alpha,
            slew_rate=0.0,
            num_time_steps=10,
            num_particles=8,
            num_epochs=1,
            policy_batch_size=4,
        )
    assert len(captured) == 1
    return captured[0]


def test_policy_gradient_clips_alpha_one_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.warns(RuntimeWarning, match=r"clipping it to 0\.9995"):
        actual = _alpha_passed_to_smc(monkeypatch, 1.0)

    assert actual == 0.9995


@pytest.mark.parametrize("alpha", (0.9, 1.65))
def test_policy_gradient_does_not_clip_other_alphas(monkeypatch: pytest.MonkeyPatch, alpha: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = _alpha_passed_to_smc(monkeypatch, alpha)

    assert actual == alpha
