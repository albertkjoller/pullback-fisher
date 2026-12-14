"""Distributions over the model parameters theta, built at a base point mu from the local geometry of the pullback manifold there."""

from .base import AbstractPosterior, AbstractTangentDistribution
from .laplace import Laplace
from .wrapped import WrappedDistribution

__all__ = ["AbstractPosterior", "AbstractTangentDistribution", "Laplace", "WrappedDistribution"]
