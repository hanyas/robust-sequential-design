"""Maps from normalised designs in [-1, 1] to a model's physical designs, and the likelihood that applies them."""

from __future__ import annotations

from typing import NamedTuple
from typing import Protocol

from distrax import ScalarAffine
from jax import Array

from robayesed.types import GaussianLikelihood
from robayesed.types import Likelihood


class DesignMap(Protocol):
    """Map from normalised designs to physical designs."""

    def forward(self, design: Array) -> Array:
        """Physical designs of normalised designs, shape (..., design_dim)."""
        ...


class AffineDesignMap(NamedTuple):
    """Affine map from normalised designs in [-1, 1] to physical designs in [low, high], per dimension.

    Attributes:
        low: float
            Physical value of a normalised design of -1.
        high: float
            Physical value of a normalised design of 1.
    """

    low: float
    high: float

    def forward(self, design: Array) -> Array:
        """Physical designs of normalised designs.

        Args:
            design: Array
                Normalised designs, shape (..., design_dim).

        Returns:
            Array
                Physical designs, shape (..., design_dim).
        """
        return ScalarAffine(shift=0.5 * (self.low + self.high), scale=0.5 * (self.high - self.low)).forward(design)


class DesignMapped(NamedTuple):
    """Likelihood of normalised designs: maps each design to physical units, then evaluates the model.

    Attributes:
        model: Likelihood
            Likelihood of physical designs.
        design_map: DesignMap
            Map from normalised to physical designs.
    """

    model: Likelihood
    design_map: DesignMap

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        return self.model.obs_dim

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        return self.model.param_dim

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        return self.model.design_dim

    def physical_design(self, design: Array) -> Array:
        """Physical designs of normalised designs.

        Args:
            design: Array
                Normalised designs, shape (..., design_dim).

        Returns:
            Array
                Physical designs, shape (..., design_dim).
        """
        return self.design_map.forward(design)

    def init(self, rng_key: Array) -> Array:
        """Initial observation of the model.

        Args:
            rng_key: Array
                Random key.

        Returns:
            Array
                Initial observation, shape (obs_dim,).
        """
        return self.model.init(rng_key)

    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Sample the next observation at a normalised design, broadcasting over leading axes.

        Args:
            rng_key: Array
                Random key, broadcast against the other inputs.
            theta: Array
                Parameters, shape (..., param_dim).
            obs: Array
                Current observation, shape (..., obs_dim).
            design: Array
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Next observation, shape (..., obs_dim).
        """
        return self.model.sample(rng_key, theta, obs, self.physical_design(design))

    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Log density of the next observation at a normalised design, broadcasting over leading axes.

        Args:
            next_obs: Array
                Next observation, shape (..., obs_dim).
            theta: Array
                Parameters, shape (..., param_dim).
            obs: Array
                Current observation, shape (..., obs_dim).
            design: Array
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self.model.log_prob(next_obs, theta, obs, self.physical_design(design))


class GaussianDesignMapped(DesignMapped):
    """Design-mapped linear-Gaussian likelihood, keeping the model's sufficient statistics."""

    def statistics(self, observation: Array, design: Array) -> tuple[Array, Array, Array]:
        """Linear-Gaussian statistics at a normalised design.

        Args:
            observation: Array
                Current observation, shape (obs_dim,).
            design: Array
                Normalised design, shape (design_dim,).

        Returns:
            tuple[Array, Array, Array]
                Observation matrix ``H``, offset ``h`` and noise covariance ``R`` of the next observation.
        """
        return self.model.statistics(observation, self.physical_design(design))


def map_designs(model: Likelihood, design_map: DesignMap) -> DesignMapped:
    """Wrap a likelihood of physical designs for normalised designs.

    Args:
        model: Likelihood
            Likelihood of physical designs.
        design_map: DesignMap
            Map from normalised to physical designs.

    Returns:
        DesignMapped
            The wrapped likelihood; linear-Gaussian models keep ``statistics`` for Kalman inference.
    """
    if isinstance(model, GaussianLikelihood):
        return GaussianDesignMapped(model, design_map)
    return DesignMapped(model, design_map)
