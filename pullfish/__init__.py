"""pullfish: matrix-free pullback Fisher geometry for differentiable models in JAX."""

from importlib.metadata import PackageNotFoundError, version

from . import geometry, likelihoods, methods, subspace
from .estimators import GeometryOptions, KernelDiffusion, NotFittedError, PosteriorEstimator
from .geometry import LocalGeometry, PullbackManifold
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
    "GaussianLikelihoodKnownVariance",
    "GaussianLikelihoodUnknownVariance",
    "GeometryOptions",
    "IndexSubspace",
    "KernelDiffusion",
    "LocalGeometry",
    "NotFittedError",
    "PosteriorEstimator",
    "PullbackManifold",
    "__version__",
    "diffuse_on_kernel",
    "geometry",
    "likelihoods",
    "methods",
    "subspace",
]
