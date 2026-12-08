from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp

from ..linalg import mat_sqrt


class ExponentialFamilyLikelihood(ABC):
    """
    Base class for exponential family distributions in canonical form:

        log p(y | η) = log h(y) + η^T T(y) - A(η)

    where
        η   : natural parameters  (P,) or (N, P)
        T(y): sufficient statistics, same shape as η
        A(η): log-partition function (scalar per sample)
        h(y): base measure (scalar per sample)

    A model maps parameters and inputs to natural parameters eta (N, P); natural_from_output converts a model's
    usual output (logits, a mean) to them. Subclasses implement sufficient_stats, log_partition, log_base_measure,
    mean_obs and var_obs, and may override mean_params, fisher and the Fisher products with closed forms.
    """

    def __eq__(self, other):
        """Same class and settings. Likelihoods are static in jit, so equal ones reuse compiled functions."""
        return type(self) is type(other) and vars(self) == vars(other)

    def __hash__(self):
        return hash((type(self), tuple(sorted(vars(self).items()))))

    def log_prob(self, y: jax.Array, eta: jax.Array) -> jax.Array:
        """
        log p(y | η) = log h(y) + η^T T(y) - A(η)

        Args:
            y   : (..., C)  observations
            eta : (..., P)  natural parameters (e.g. output of a neural network)
        Returns:
            log_p : (...)   scalar log-probability per sample
        """
        T = self.sufficient_stats(y)  # per sample (..., P)
        product = jnp.sum(eta * T, axis=-1, keepdims=True)  # per sample (..., 1)
        log_h = self.log_base_measure(y)
        A = self.log_partition(eta)
        return log_h + product - A

    def natural_from_output(self, output: jax.Array) -> jax.Array:
        """
        Natural parameters from a model's usual output for this likelihood (e.g. logits or a mean), the link used
        by the estimators. Default: the output already holds the natural parameters.
        Args:
            output: (N, ...) model output
        Returns:
            eta: (N, P) natural parameters
        """
        return output

    @abstractmethod
    def log_partition(self, eta):
        """A(η) — log-partition / cumulant function."""

    @abstractmethod
    def sufficient_stats(self, y):
        """T(y) — sufficient statistics"""

    @abstractmethod
    def log_base_measure(self, y):
        """log h(y) — base measure."""

    @abstractmethod
    def mean_obs(self, eta):
        """E[y] per data point, for predictions."""

    @abstractmethod
    def var_obs(self, eta):
        """Var[y] per data point, for predictions. For vector y, the variance of each component (diagonal of Cov[y])."""

    def mean_params(self, eta: jax.Array) -> jax.Array:
        """μ = E[T(y)] = ∇_η A(η). Default: automatic differentiation.  Override for closed forms."""
        return jax.grad(lambda e: jnp.sum(self.log_partition(e)))(eta)  # Shape: (..., P)

    def fisher(self, eta):
        """
        I(η) = Cov[T(y)] = ∇²_η A(η)

        Default: autograd (Hessian of A summed over batch).
        Override with closed-form expressions for efficiency.

        Returns: (..., P, P)
        """

        # The Hessian of A is the Jacobian of its gradient, the mean parameters
        def mean_params_row(e_row):
            return self.mean_params(e_row[None, :])[0]

        return jax.vmap(jax.jacfwd(mean_params_row))(eta)  # Shape: (..., P, P)

    def fisher_state(self, eta):
        """Per-point quantities needed for the Fisher products. Default: dense blocks and their symmetric root."""
        F = self.fisher(eta)  # (N, P, P)
        return {"F": F, "L": mat_sqrt(F)}

    def fvp(self, state, v):
        """F v per data point.  (N, P, P) x (N, P) -> (N, P)"""
        return jnp.einsum("npq,nq->np", state["F"], v)

    def sqrt_fisher_vp(self, state, v):
        """
        L v per data point, so that L @ N(0, I) has covariance F.  (N, P, P) x (N, P) -> (N, P)

        L is any (P, P) factor with L L^T = F, not necessarily the symmetric root (the default here). Two such factors
        differ by an orthogonal Q, L' = L Q, and the geometry depends on L only through L L^T. The choice is therefore
        purely computational: override with the cheapest numerically stable factor.
        """
        return jnp.einsum("npq,nq->np", state["L"], v)

    def sqrt_fisher_T_vp(self, state, v):
        """L^T v per data point, so that |L^T v|^2 = v^T F v.  (N, P, P) x (N, P) -> (N, P)"""
        return jnp.einsum("nqp,nq->np", state["L"], v)
