"""Dense materializations of the metric, for testing and small problems. Everything else uses matrix-free products."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from .manifold import LocalGeometry


@jax.jit
def materialize_ggn(geo: LocalGeometry) -> jax.Array:
    """The dense (K, K) GGN J^T I J at mu, from K products with geo.ggn_v."""
    return jax.vmap(geo.ggn_v)(jnp.eye(geo.K, dtype=geo.coords_mu.dtype))


@jax.jit
def materialize_metric(geo: LocalGeometry) -> jax.Array:
    """The dense (K, K) metric G at mu, from K products with geo.metric_v."""
    return jax.vmap(geo.metric_v)(jnp.eye(geo.K, dtype=geo.coords_mu.dtype))
