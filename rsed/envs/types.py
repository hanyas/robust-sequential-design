"""Env containers: thin config bundles for SSM, MDP, and BAMDP."""

from __future__ import annotations

from typing import NamedTuple

from jax import Array

from rsed.policy.arch import Normalizer
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics
from rsed.types import Dynamics
from rsed.types import Likelihood
from rsed.types import MDPReward
from rsed.types import Prior


class SSM(NamedTuple):
    """State-space model: observation likelihood + prior over its parameters."""

    likelihood: Likelihood
    prior: Prior
    num_time_steps: int

    @property
    def obs_dim(self) -> int:
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        return self.likelihood.param_dim


class MDP(NamedTuple):
    """Markov decision process: sample-able dynamics + reward."""

    dynamics: Dynamics
    reward_fn: MDPReward
    num_time_steps: int

    @property
    def obs_dim(self) -> int:
        return self.dynamics.obs_dim

    @property
    def design_dim(self) -> int:
        return self.dynamics.design_dim


class BAMDP(NamedTuple):
    """Belief-augmented MDP: belief-conditioned dynamics + robust reward."""

    dynamics: BeliefDynamics
    reward_fn: BAMDPReward
    num_time_steps: int
    normalizer: Normalizer | None = None

    @property
    def obs_dim(self) -> int:
        return self.dynamics.obs_dim

    @property
    def design_dim(self) -> int:
        return self.dynamics.design_dim

    @property
    def param_dim(self) -> int:
        return self.dynamics.param_dim
