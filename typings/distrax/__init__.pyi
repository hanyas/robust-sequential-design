"""JAX-specific type overlay for the Distrax APIs used by this project.

Distrax declares array-producing methods with the broader ``chex.Array``
alias. Robayesed executes these methods through JAX, so their outputs are
narrowed to ``jax.Array`` here.
"""

from collections.abc import Callable
from collections.abc import Sequence
from typing import TypeAlias

from chex import Array as ArrayLike
from jax import Array
from jax.numpy import dtype

SampleShape: TypeAlias = int | Sequence[int]


class Bijector:
    def __init__(
        self,
        event_ndims_in: int,
        event_ndims_out: int | None = None,
        is_constant_jacobian: bool = False,
        is_constant_log_det: bool | None = None,
    ) -> None: ...

    def forward(self, x: Array) -> Array: ...
    def inverse(self, y: Array) -> Array: ...
    def forward_log_det_jacobian(self, x: Array) -> Array: ...
    def inverse_log_det_jacobian(self, y: Array) -> Array: ...
    def forward_and_log_det(self, x: Array) -> tuple[Array, Array]: ...
    def inverse_and_log_det(self, y: Array) -> tuple[Array, Array]: ...

    @property
    def event_ndims_in(self) -> int: ...

    @property
    def event_ndims_out(self) -> int: ...

    @property
    def is_constant_jacobian(self) -> bool: ...

    @property
    def is_constant_log_det(self) -> bool: ...

    @property
    def name(self) -> str: ...

    def same_as(self, other: Bijector) -> bool: ...


BijectorLike: TypeAlias = Bijector | Callable[[Array], Array]


class Block(Bijector):
    def __init__(self, bijector: BijectorLike, ndims: int) -> None: ...


class Lambda(Bijector):
    def __init__(
        self,
        forward: Callable[[Array], Array] | None = None,
        inverse: Callable[[Array], Array] | None = None,
        forward_log_det_jacobian: Callable[[Array], Array] | None = None,
        inverse_log_det_jacobian: Callable[[Array], Array] | None = None,
        event_ndims_in: int | None = None,
        event_ndims_out: int | None = None,
        is_constant_jacobian: bool | None = None,
    ) -> None: ...


class ScalarAffine(Bijector):
    def __init__(
        self,
        shift: ArrayLike | float,
        scale: ArrayLike | float | None = None,
        log_scale: ArrayLike | float | None = None,
    ) -> None: ...


class Tanh(Bijector):
    def __init__(self) -> None: ...


class Distribution:
    def log_prob(self, value: Array) -> Array: ...
    def prob(self, value: Array) -> Array: ...
    def sample(self, *, seed: Array | int, sample_shape: SampleShape = ()) -> Array: ...
    def sample_and_log_prob(
        self,
        *,
        seed: Array | int,
        sample_shape: SampleShape = (),
    ) -> tuple[Array, Array]: ...
    def kl_divergence(self, other_dist: object, **kwargs: object) -> Array: ...
    def entropy(self) -> Array: ...
    def log_cdf(self, value: Array) -> Array: ...
    def cdf(self, value: Array) -> Array: ...
    def survival_function(self, value: Array) -> Array: ...
    def log_survival_function(self, value: Array) -> Array: ...
    def mean(self) -> Array: ...
    def median(self) -> Array: ...
    def variance(self) -> Array: ...
    def stddev(self) -> Array: ...
    def mode(self) -> Array: ...
    def cross_entropy(self, other_dist: object, **kwargs: object) -> Array: ...

    @property
    def event_shape(self) -> tuple[int, ...]: ...

    @property
    def batch_shape(self) -> tuple[int, ...]: ...

    @property
    def name(self) -> str: ...

    @property
    def dtype(self) -> object: ...

    def __getitem__(self, index: object) -> Distribution: ...


DistributionLike: TypeAlias = Distribution


class Beta(Distribution):
    def __init__(self, alpha: ArrayLike | float, beta: ArrayLike | float) -> None: ...


class Categorical(Distribution):
    def __init__(
        self,
        logits: ArrayLike | None = None,
        probs: ArrayLike | None = None,
        dtype: dtype | type = int,
    ) -> None: ...


class Dirichlet(Distribution):
    def __init__(self, concentration: ArrayLike) -> None: ...


class MixtureSameFamily(Distribution):
    def __init__(self, mixture_distribution: Categorical, components_distribution: DistributionLike) -> None: ...


class MultivariateNormalDiag(Distribution):
    def __init__(
        self,
        loc: ArrayLike | None = None,
        scale_diag: ArrayLike | None = None,
    ) -> None: ...


class MultivariateNormalTri(Distribution):
    def __init__(
        self,
        loc: ArrayLike | None = None,
        scale_tri: ArrayLike | None = None,
        is_lower: bool = True,
    ) -> None: ...


class MultivariateNormalFullCovariance(MultivariateNormalTri):
    def __init__(
        self,
        loc: ArrayLike | None = None,
        covariance_matrix: ArrayLike | None = None,
    ) -> None: ...


class Normal(Distribution):
    def __init__(self, loc: ArrayLike | float, scale: ArrayLike | float) -> None: ...


class Transformed(Distribution):
    def __init__(self, distribution: DistributionLike, bijector: BijectorLike) -> None: ...


__version__: str
