"""The Laplace approximation, a Gaussian in the subspace coordinates centred at mu."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..geometry import LocalGeometry, PullbackManifold
from .base import AbstractTangentDistribution


class Laplace(AbstractTangentDistribution):
    """
    The Laplace approximation theta = embed(coords_mu + v), v ~ N(0, G^{-1}), with G the pullback metric at mu:

        G = J^T I J + alpha I = V diag(alpha + lambda) V^T + alpha (I - V V^T),

    lambda the eigenvalues of A^T A for the whitened Jacobian A, V (K, r) their eigenvectors (the right singular vectors of A), and
    alpha the prior precision. With decomposition="lanczos" G is the rank-r metric G_r.

    Defined by its local geometry, built at mu (typically the MAP) for the data and data_scale it is fitted on, e.g.
    Laplace(manifold.get_local_geometry(theta_map, X)). mu and the manifold are read from it, and sampling and densities use it, so
    neither X nor a geometry is needed, and a geometry passed to the methods is ignored.
    """

    geo: LocalGeometry  # the local geometry at mu, for the data it was fitted on

    @property
    def manifold(self) -> PullbackManifold:
        return self.geo.manifold

    @property
    def mu(self) -> jax.Array:
        return self.geo.mu

    def local_geometry(self, X: jax.Array | None = None, data_scale: float = 1.0) -> LocalGeometry:
        """The stored geometry; X and data_scale are not used."""
        return self.geo

    def _sample_tangent(self, key: jax.Array, geo: LocalGeometry | None = None) -> jax.Array:
        """v = G^{-1/2} epsilon with epsilon ~ N(0, I), so v ~ N(0, G^{-1})."""
        epsilon = jax.random.normal(key, (self.geo.K,), dtype=self.geo.coords_mu.dtype)
        return self.geo.metric_power_v(epsilon, power=-0.5)

    def _log_prob_tangent(self, v: jax.Array, geo: LocalGeometry | None = None) -> jax.Array:
        """log N(v; 0, G^{-1}) = -1/2 v^T G v + 1/2 log|G| - K/2 log(2 pi)."""
        K = self.geo.K
        return -0.5 * self._quadratic_form(v) + 0.5 * self.geo.log_det_metric() - K / 2 * jnp.log(2 * jnp.pi)

    def _quadratic_form(self, v: jax.Array) -> jax.Array:
        """
        v^T G v. With more parameters than outputs (K > O) and the full spectrum, G = A^T A + alpha I exactly, so
        v^T G v = alpha |v|^2 + |A v|^2 takes one product with A instead of one with G (a JVP and a VJP).
        """
        geo = self.geo
        if geo.K > geo.O and geo.manifold.decomposition != "lanczos":
            return geo.manifold.prior_precision * v @ v + jnp.sum(geo.Av(v) ** 2)
        return v @ geo.metric_power_v(v, power=1.0)

    def _entropy_tangent(self, geo: LocalGeometry | None = None) -> jax.Array:
        """H[N(0, G^{-1})] = K/2 (1 + log(2 pi)) - 1/2 log|G|."""
        K = self.geo.K
        return K / 2 * (1 + jnp.log(2 * jnp.pi)) - 0.5 * self.geo.log_det_metric()
