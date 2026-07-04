"""score_climbing must refuse alpha == 1.

At alpha exactly 1 the Feynman-Kac potentials are uniform, so the twisted
path measure carries no design signal, while ``sign = -1`` turns the
M-step into minimising the policy's own log-likelihood — a silent entropy
explosion rather than an error.
"""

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
