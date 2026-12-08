"""Subspaces: inference over all parameters, or over a subset with the others frozen at their trained values."""

import abc

import jax
import jax.numpy as jnp


class Subspace(abc.ABC):
    @abc.abstractmethod
    def project(self, theta: jax.Array) -> jax.Array:
        """All parameters theta (K_full,) -> subspace coordinates coords (K,)."""

    @abc.abstractmethod
    def embed(self, coords: jax.Array, anchor: jax.Array) -> jax.Array:
        """Subspace coordinates coords (K,) -> all parameters (K_full,), the rest taken from anchor (K_full,)."""


class FullSpace(Subspace):
    """Inference over the full coordinate space."""

    def project(self, theta: jax.Array) -> jax.Array:
        return theta

    def embed(self, coords: jax.Array, anchor: jax.Array) -> jax.Array:
        return coords

    def __hash__(self):
        return hash(FullSpace)

    def __eq__(self, other):
        return isinstance(other, FullSpace)


class IndexSubspace(Subspace):
    """
    For subspace inference, only allow a subset of the coordinates to vary. The rest are frozen at the anchor.

    `mask` is a boolean array over the full coordinate vector, or an array of indices.
    """

    def __init__(self, mask: jax.Array | list | tuple):
        mask = jnp.asarray(mask)
        idx = jnp.flatnonzero(mask) if mask.dtype == jnp.bool_ else jnp.unique(mask)
        self.indices = jnp.asarray(idx, dtype=jnp.int32)
        self._hash = hash(self.indices.tobytes())

    @classmethod
    def from_pytree_mask(cls, params, mask) -> "IndexSubspace":
        """
        The subspace of the parameters marked True in mask, the others are frozen. Coordinates are ordered as in
        jax.flatten_util.ravel_pytree(params).

        Each mask leaf is either a bool, which selects or freezes the whole parameter leaf, or a boolean array
        broadcastable to the leaf's shape, which selects single entries. For example, to vary only the last layer:

            mask = jax.tree.map(lambda p: False, params)
            mask[-1] = jax.tree.map(lambda p: True, params[-1])

        Args:
            params: the model's parameter pytree
            mask: pytree with the structure of params, of bools or boolean arrays
        Returns:
            IndexSubspace over the flattened parameters
        """
        leaves = jax.tree.map(lambda p, m: jnp.ravel(jnp.broadcast_to(jnp.asarray(m, dtype=bool), jnp.shape(p))), params, mask)
        return cls(jnp.concatenate(jax.tree.leaves(leaves)))

    def project(self, theta: jax.Array):
        return theta[self.indices]

    def embed(self, coords: jax.Array, anchor: jax.Array):
        # the indices are sorted and unique by construction, which lets XLA skip the checks
        return anchor.at[self.indices].set(coords, indices_are_sorted=True, unique_indices=True, mode="promise_in_bounds")

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, IndexSubspace) and jnp.array_equal(self.indices, other.indices)
