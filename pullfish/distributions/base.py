"""
Distributions over the model parameters theta, built at a base point mu (e.g. the MAP) from the local geometry of the pullback
manifold there.

Every distribution is an equinox Module, so it passes through jit, vmap and grad like an array. The methods need the local geometry
at mu: pass it as geo if you have it, otherwise the distribution uses its own (Laplace stores one) or builds it from the data X.

Draws and densities are for the full parameter vector theta (K_full,), but only the subspace coordinates vary; the other parameters
stay at their values in mu. A density is therefore a density over the subspace coordinates.
"""

import abc

import equinox as eqx
import jax
from equinox import AbstractVar

from ..geometry import LocalGeometry, PullbackManifold


class AbstractPosterior(eqx.Module):
    """A distribution over parameters theta, built at the base point mu on a pullback manifold."""

    manifold: AbstractVar[PullbackManifold]  # the model, likelihood, prior and subspace
    mu: AbstractVar[jax.Array]  # (K_full,) centre, all parameters

    def local_geometry(self, X: jax.Array, data_scale: float = 1.0) -> LocalGeometry:
        """
        The local geometry at mu for the data X.
        Args:
            X: (N, ...) data points
            data_scale: scale of the data term, e.g. N/B when batching
        Returns:
            LocalGeometry at mu
        """
        return self.manifold.get_local_geometry(self.mu, X, data_scale)

    def _geometry(self, X: jax.Array | None, geo: LocalGeometry | None) -> LocalGeometry:
        """geo if given, otherwise local_geometry(X) (which a distribution that stores its geometry returns without X)."""
        return self.local_geometry(X) if geo is None else geo

    @abc.abstractmethod
    def sample(self, key: jax.Array, X: jax.Array | None = None, geo: LocalGeometry | None = None):
        """
        One draw.
        Args:
            key: PRNG key
            X: (N, ...) data points; not needed when geo is given or the distribution stores its geometry
            geo: local geometry at mu
        Returns:
            theta (K_full,) and diagnostics (None if there are none)
        """

    @abc.abstractmethod
    def log_prob(self, theta: jax.Array, X: jax.Array | None = None, geo: LocalGeometry | None = None) -> jax.Array:
        """
        Log-density at theta.
        Args:
            theta: (K_full,) all parameters
            X, geo: as in sample
        Returns:
            scalar log-density
        """

    @abc.abstractmethod
    def entropy(self, X: jax.Array | None = None, samples: jax.Array | None = None, geo: LocalGeometry | None = None) -> jax.Array:
        """
        Entropy, in closed form where there is one, otherwise estimated from samples.
        Args:
            X, geo: as in sample
            samples: (S, K_full) draws of this distribution, needed when there is no closed form
        Returns:
            scalar entropy
        """

    def sample_batch(self, keys: jax.Array, X: jax.Array | None = None, chunk_size: int | None = None, geo: LocalGeometry | None = None):
        """
        Many draws, sharing one local geometry.
        Args:
            keys: (S, 2) PRNG keys
            X, geo: as in sample
            chunk_size: draws per vectorized chunk (jax.lax.map); None: all at once
        Returns:
            thetas (S, K_full) and diagnostics
        """
        geo = self._geometry(X, geo)
        draw = lambda key: self.sample(key, X, geo)
        return jax.vmap(draw)(keys) if chunk_size is None else jax.lax.map(draw, keys, batch_size=chunk_size)


class AbstractTangentDistribution(AbstractPosterior):
    """
    A distribution of tangent vectors v (K,) at mu. A tangent vector is a displacement of the subspace coordinates from mu:
    theta = embed(coords_mu + v), the flat exponential map.

    Subclasses implement the three tangent methods. They receive the local geometry at mu when the caller has one, and None
    otherwise. A distribution that stores its geometry (Laplace) may ignore it.
    """

    @abc.abstractmethod
    def _sample_tangent(self, key: jax.Array, geo: LocalGeometry | None = None) -> jax.Array:
        """One tangent vector v (K,) at mu."""

    @abc.abstractmethod
    def _log_prob_tangent(self, v: jax.Array, geo: LocalGeometry | None = None) -> jax.Array:
        """Log-density of the tangent vector v (K,)."""

    @abc.abstractmethod
    def _entropy_tangent(self, geo: LocalGeometry | None = None) -> jax.Array:
        """Entropy of the distribution of v, in closed form."""

    def tangent_to_theta(self, v: jax.Array) -> jax.Array:
        """theta = embed(coords_mu + v): the step from mu along v, the flat exponential map."""
        subspace = self.manifold.subspace
        return subspace.embed(subspace.project(self.mu) + v, self.mu)

    def theta_to_tangent(self, theta: jax.Array) -> jax.Array:
        """v = project(theta) - coords_mu, the inverse of tangent_to_theta on the subspace through mu."""
        subspace = self.manifold.subspace
        return subspace.project(theta) - subspace.project(self.mu)

    def sample(self, key: jax.Array, X: jax.Array | None = None, geo: LocalGeometry | None = None):
        """theta = tangent_to_theta(v), with v from _sample_tangent."""
        diagnostics = None  # no diagnostics for tangent distributions
        return self.tangent_to_theta(self._sample_tangent(key, geo)), diagnostics

    def log_prob(self, theta: jax.Array, X: jax.Array | None = None, geo: LocalGeometry | None = None) -> jax.Array:
        """
        The log-density of theta's tangent vector at mu, _log_prob_tangent(theta_to_tangent(theta)). Shifting by coords_mu
        does not change volumes, so no Jacobian term is needed.
        """
        return self._log_prob_tangent(self.theta_to_tangent(theta), geo)

    def entropy(self, X: jax.Array | None = None, samples: jax.Array | None = None, geo: LocalGeometry | None = None) -> jax.Array:
        """A tangent distribution must have a closed-form entropy, so samples are not needed."""
        return self._entropy_tangent(geo)

    def sample_batch(self, keys: jax.Array, X: jax.Array | None = None, chunk_size: int | None = None, geo: LocalGeometry | None = None):
        """
        Many draws, as in AbstractPosterior.sample_batch, but without first building the geometry from X: geo is passed to the
        draws as given, possibly None, since a tangent distribution may not need it (Laplace uses its own).
        """
        draw = lambda key: self.sample(key, X, geo)
        return jax.vmap(draw)(keys) if chunk_size is None else jax.lax.map(draw, keys, batch_size=chunk_size)
