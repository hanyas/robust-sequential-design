"""score_climbing must refuse alpha == 1."""

from __future__ import annotations

import pytest

from rsed.bamdp import score_climbing


def test_score_climbing_rejects_alpha_one() -> None:
    with pytest.raises(ValueError, match="alpha == 1"):
        score_climbing(
            rng_key=None,
            policy=None,
            dynamics=None,
            reward_fn=None,
            alpha=1.0,
            slew_rate=0.0,
            num_time_steps=10,
            num_particles=8,
            num_epochs=1,
            policy_batch_size=4,
        )
