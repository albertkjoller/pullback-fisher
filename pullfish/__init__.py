"""pullfish: matrix-free pullback Fisher geometry for differentiable models in JAX."""

from importlib.metadata import PackageNotFoundError, version

from . import distributions, geometry, likelihoods, methods, subspace
from .distributions import Laplace, WrappedDistribution
from .estimators import (
    GeometryOptions,
    KernelDiffusion,
    LaplaceApproximation,
    NotFittedError,
    PosteriorEstimator,
    PullbackEstimator,
    TangentEstimator,
    Wrapped,
)
from .geometry import GaussNewtonSettings, LocalGeometry, PullbackManifold
from .likelihoods import BernoulliLikelihood, CategoricalLikelihood, GaussianLikelihoodKnownVariance, GaussianLikelihoodUnknownVariance
from .methods.diffusion import diffuse_on_kernel
from .subspace import FullSpace, IndexSubspace

try:
    __version__ = version("pullfish")
except PackageNotFoundError:  # not installed, e.g. run from a source checkout
    __version__ = "0.0.0"

__all__ = [
    "BernoulliLikelihood",
    "CategoricalLikelihood",
    "FullSpace",
    "GaussNewtonSettings",
    "GaussianLikelihoodKnownVariance",
    "GaussianLikelihoodUnknownVariance",
    "GeometryOptions",
    "IndexSubspace",
    "KernelDiffusion",
    "Laplace",
    "LaplaceApproximation",
    "LocalGeometry",
    "NotFittedError",
    "PosteriorEstimator",
    "PullbackEstimator",
    "PullbackManifold",
    "TangentEstimator",
    "Wrapped",
    "WrappedDistribution",
    "__version__",
    "diffuse_on_kernel",
    "distributions",
    "geometry",
    "likelihoods",
    "methods",
    "subspace",
]
