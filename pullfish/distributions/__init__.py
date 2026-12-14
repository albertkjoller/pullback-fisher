"""Distributions over the model parameters theta, built at a base point mu from the local geometry of the pullback manifold there."""

from .base import AbstractTangentDistribution, AbstractPosterior
from .laplace import Laplace

__all__ = ["AbstractTangentDistribution", "AbstractPosterior", "Laplace"]
