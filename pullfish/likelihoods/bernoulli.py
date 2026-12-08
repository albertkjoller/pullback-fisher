import jax.nn as jnn
import jax.numpy as jnp

from .base import ExponentialFamilyLikelihood


class BernoulliLikelihood(ExponentialFamilyLikelihood):
    def natural_from_output(self, output):
        """One logit per data point, (N,) or (N, 1): the natural parameter itself."""
        return output.reshape(output.shape[0], 1)  # (N, 1)

    def sufficient_stats(self, y):
        """T(y) = y for Bernoulli distribution."""
        return y  # (..., 1)

    def log_partition(self, eta):
        """A(η) = log(1 + exp(η)) for Bernoulli distribution."""
        return jnn.softplus(eta[..., 0])[..., None]  # (..., 1)

    def log_base_measure(self, y):
        """log h(y) = 0 for Bernoulli distribution."""
        return jnp.zeros_like(y)  # (..., 1)

    def mean_params(self, eta):
        """mu = E[T(y)] = ∇_η A(η) = σ(η) for Bernoulli distribution."""
        return jnn.sigmoid(eta[..., 0])[..., None]  # (..., 1)

    def fisher(self, eta):
        """I(η) = Cov[T(y)] = ∇²_η A(η) = σ(η) * (1 - σ(η)) for Bernoulli distribution."""
        return jnp.exp(jnn.log_sigmoid(eta[..., 0]) + jnn.log_sigmoid(-eta[..., 0]))[..., None, None]  # (..., 1, 1)

    def fisher_state(self, eta):
        """
        The scalar Fisher F = σ(η)(1 - σ(η)) = σ(η)σ(-η) per data point and its square root, both computed from
        log F = log σ(η) + log σ(-η).

        The direct form fails for large η: σ(η) rounds to 1 above η ≈ 17 in float32, so 1 - σ(η) = 0, F = 0, and the
        gradient of sqrt(F) is infinite (NaN). In log space F stays positive and both gradients stay finite.
        """
        log_F = jnn.log_sigmoid(eta) + jnn.log_sigmoid(-eta)
        return {"F": jnp.exp(log_F), "sqrt_F": jnp.exp(0.5 * log_F)}  # (..., 1)

    def fvp(self, state, v):
        return state["F"] * v

    def sqrt_fisher_vp(self, state, v):
        return state["sqrt_F"] * v

    def sqrt_fisher_T_vp(self, state, v):
        return state["sqrt_F"] * v

    def mean_obs(self, eta):
        """E[y] = E[T(y)] = σ(η) for Bernoulli distribution."""
        return jnn.sigmoid(jnp.squeeze(eta, axis=-1))  # (...,)

    def var_obs(self, eta):
        """Var[y] = Var[T(y)] = σ(η) * (1 - σ(η)) for Bernoulli distribution."""
        p = self.mean_obs(eta)
        return p * (1 - p)  # (...,)
