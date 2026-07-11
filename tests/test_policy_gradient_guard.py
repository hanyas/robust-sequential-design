"""policy_gradient must refuse alpha == 1."""

from __future__ import annotations

import pytest

from robayesed.bamdp import policy_gradient


def test_policy_gradient_rejects_alpha_one() -> None:
    with pytest.raises(ValueError, match="alpha == 1"):
        policy_gradient(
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
