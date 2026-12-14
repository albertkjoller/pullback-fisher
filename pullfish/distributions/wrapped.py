"""Tangent distributions pushed onto the manifold by the approximate exponential map."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..geometry import LocalGeometry, PullbackManifold
from ..geometry.maps import DEFAULT_GN_SETTINGS, GaussNewtonSettings, approx_expmap, approx_logmap, log_det_dlogmap
from .base import AbstractPosterior, AbstractTangentDistribution


class WrappedDistribution(AbstractPosterior):
    """
    The distribution of theta = approx_expmap_mu(v), with v drawn from a tangent distribution (the base) at mu:

        log q(theta) = base._log_prob_tangent(approx_logmap_mu(theta)) + log|det d approx_logmap / d coords|.

    Works for any AbstractTangentDistribution; WrappedDistribution(Laplace(geo)) is the wrapped Laplace approximation. The local
    geometry comes from the base (stored for Laplace).
    """

    base: AbstractTangentDistribution
    settings: GaussNewtonSettings = eqx.field(static=True, default=DEFAULT_GN_SETTINGS)

    @property
    def manifold(self) -> PullbackManifold:
        return self.base.manifold

    @property
    def mu(self) -> jax.Array:
        return self.base.mu

    def local_geometry(self, X: jax.Array | None = None, data_scale: float = 1.0) -> LocalGeometry:
        """The base's local geometry: stored for Laplace, otherwise built at mu from X."""
        return self.base.local_geometry(X, data_scale)

    def sample(self, key: jax.Array, X: jax.Array | None = None, geo: LocalGeometry | None = None):
        """Draw v from the base and map it with approx_expmap. Returns theta and the solver's diagnostics."""
        geo = self._geometry(X, geo)
        return approx_expmap(geo, self.base._sample_tangent(key, geo), self.settings)

    def log_prob(self, theta: jax.Array, X: jax.Array | None = None, geo: LocalGeometry | None = None) -> jax.Array:
        """The base's log-density at approx_logmap(theta), plus the change of variables log_det_dlogmap(theta)."""
        geo = self._geometry(X, geo)
        return self.base._log_prob_tangent(approx_logmap(geo, theta), geo) + log_det_dlogmap(geo, theta)

    def entropy(self, X: jax.Array | None = None, samples: jax.Array | None = None, geo: LocalGeometry | None = None) -> jax.Array:
        """
        H[q] = H[base] - E_q[log|det d logmap / d coords|], the expectation estimated from samples (draws of this distribution),
        which are required.
        """
        if samples is None:
            raise ValueError("WrappedDistribution.entropy has no closed form; pass samples drawn from this distribution")
        geo = self._geometry(X, geo)
        log_dets = jax.vmap(lambda theta: log_det_dlogmap(geo, theta))(samples)
        return self.base._entropy_tangent(geo) - jnp.mean(log_dets)
