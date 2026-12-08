import jax.nn as jnn
import jax.numpy as jnp

from .base import ExponentialFamilyLikelihood


class GaussianLikelihoodKnownVariance(ExponentialFamilyLikelihood):
    """Gaussian likelihood with known, fixed observation variance sigma^2.

    Natural parameter eta = mu/sigma (the predictive mean, in units of sigma).
    sigma is a fixed hyperparameter of the likelihood, not learned.
    """

    def __init__(self, sigma=1.0):
        self.sigma = float(sigma)

    def natural_from_output(self, mean):
        """The predicted mean per data point, (N,) or (N, 1), to eta = mean / sigma."""
        return mean.reshape(mean.shape[0], 1) / self.sigma  # Shape: (N, 1)

    def sufficient_stats(self, y):
        """T(y) = y/sigma for a Gaussian with known variance."""
        return y / self.sigma  # Shape: (..., 1)

    def log_partition(self, eta):
        """A(η) = η^2/2 for a Gaussian with known variance."""
        return (0.5 * eta[..., 0] ** 2)[..., None]  # Shape: (..., 1)

    def log_base_measure(self, y):
        """log h(y) = -0.5*(y/sigma)^2 - log(sigma*sqrt(2*pi)) for a Gaussian with known variance."""
        return -0.5 * (y / self.sigma) ** 2 - jnp.log(self.sigma * jnp.sqrt(2 * jnp.pi))  # Shape: (..., 1)

    def mean_params(self, eta):
        """mu = E[T(y)] = ∇_η A(η) = η for a Gaussian with known variance."""
        return eta  # Shape: (..., 1)

    def fisher(self, eta):
        """I(η) = ∇²_η A(η) = 1 (constant) for a Gaussian with known variance."""
        return jnp.ones_like(eta[..., 0])[..., None, None]  # Shape: (..., 1, 1)

    def fisher_state(self, eta):
        """The Fisher is the identity, so there is nothing to precompute."""
        return {}

    def fvp(self, state, v):
        return v

    def sqrt_fisher_vp(self, state, v):
        return v

    def sqrt_fisher_T_vp(self, state, v):
        return v

    def mean_obs(self, eta):
        """E[y] = sigma * η for a Gaussian with known variance."""
        return self.sigma * jnp.squeeze(eta, axis=-1)  # Shape: (...,)

    def var_obs(self, eta):
        """Var[y] = sigma^2 (constant) for a Gaussian with known variance."""
        return self.sigma**2 * jnp.ones_like(eta[..., 0])  # Shape: (...,)


class GaussianLikelihoodUnknownVariance(ExponentialFamilyLikelihood):
    """Gaussian likelihood whose mean and variance are both set by the model, through its outputs (see
    natural_from_output), instead of a fixed variance. The variance may depend on the input (heteroscedastic) or not.

    The natural parameters are eta = (eta1, eta2) = (mu/var, -1/(2 var)), which needs eta2 < 0.
    natural_from_output maps a model's (mean, raw noise) output to them with that constraint built in, which
    the estimators use by default. A model that outputs natural parameters directly (link="natural") must keep
    eta2 < 0 itself. Either way the constraint is part of the model, so J = d(eta)/d(theta) includes it, J, the
    Fisher and the mean parameters share one coordinate system, and G = J^T I J is the proper pullback of the
    Fisher.
    """

    def __init__(self, min_var=1e-6):
        self.min_var = float(min_var)  # lower bound on the variance in natural_from_output

    def natural_from_output(self, output):
        """
        Natural parameters from the model's output (mean, raw) per data point, (N, 2) -> (N, 2):

            var = softplus(raw) + min_var,   eta = (mean / var, -1 / (2 var)).

        raw is an unconstrained noise level. softplus keeps var > min_var, so eta2 < 0 for any output.
        """
        var = jnn.softplus(output[..., 1]) + self.min_var
        return jnp.stack([output[..., 0] / var, -0.5 / var], axis=-1)  # Shape: (N, 2)

    def sufficient_stats(self, y):
        """T(y) = (y, y^2) for a Gaussian with unknown variance."""
        return jnp.stack([y[..., 0], y[..., 0] ** 2], axis=-1)  # Shape: (..., 2)

    def log_partition(self, eta):
        """A(η) = -eta1^2/(4*eta2) - 0.5*log(-2*eta2) for a Gaussian with unknown variance."""
        eta1, eta2 = eta[..., 0], eta[..., 1]
        return -(eta1**2 / (4 * eta2) + 0.5 * jnp.log(-2 * eta2))[..., None]  # Shape: (..., 1)

    def log_base_measure(self, y):
        """log h(y) = -0.5*log(2*pi) for a Gaussian with unknown variance."""
        return -0.5 * jnp.log(2 * jnp.pi) * jnp.ones_like(y)  # Shape: (..., 1)

    def mean_params(self, eta):
        """mu = E[T(y)] = ∇_η A(η) = (m, m^2 + v), with m = E[y] and v = Var[y]."""
        m, v = self.mean_obs(eta), self.var_obs(eta)
        return jnp.stack([m, m**2 + v], axis=-1)  # Shape: (..., 2)

    def fisher(self, eta):
        """
        I(η) = Cov[T(y)] = ∇²_η A(η), with T(y) = (y, y^2), m = E[y] and v = Var[y]:

            Var[y] = v,   Cov[y, y^2] = 2 m v,   Var[y^2] = 2 v^2 + 4 m^2 v.
        """
        m, v = self.mean_obs(eta), self.var_obs(eta)
        I12 = 2 * m * v
        rows = [jnp.stack([v, I12], axis=-1), jnp.stack([I12, 2 * v**2 + 4 * m**2 * v], axis=-1)]
        return jnp.stack(rows, axis=-2)  # Shape: (..., 2, 2)

    def mean_obs(self, eta):
        """E[y] = -eta1/(2*eta2) for a Gaussian with unknown variance."""
        return -eta[..., 0] / (2 * eta[..., 1])  # Shape: (...,)

    def var_obs(self, eta):
        """Var[y] = -1/(2*eta2) for a Gaussian with unknown variance."""
        return -1 / (2 * eta[..., 1])  # Shape: (...,)
