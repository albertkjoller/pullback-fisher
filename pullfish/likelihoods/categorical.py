import jax.nn as jnn
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from .base import ExponentialFamilyLikelihood


class CategoricalLikelihood(ExponentialFamilyLikelihood):
    """
    Categorical distribution over K classes, with labels y in {0, ..., K-1}, in reference-class form: the last class
    is the reference, with its natural parameter fixed at 0, so the natural parameters eta are (..., K-1). The model
    still outputs K logits, and natural_from_output turns them into eta.

    This is the identifiable parameterization: a K-class categorical has K-1 degrees of freedom, so with K natural
    parameters the Fisher always has a zero eigenvalue, along "add a constant to every logit". Fixing the reference
    removes that direction, and the (K-1, K-1) Fisher is positive definite (for finite eta, where every p_k > 0).

    mean_obs and var_obs give all K classes, the reference included, for predictions.
    """

    def __init__(self, num_classes):
        self.num_classes = num_classes

    def natural_from_output(self, logits):
        """
        K logits per data point, (N, K), to the K-1 natural parameters eta_k = logit_k - logit_{K-1}, relative to the
        reference class. softmax(logits) = softmax([eta, 0]), since softmax ignores a constant added to every logit.
        """
        return logits[..., :-1] - logits[..., -1:]  # Shape: (N, K-1)

    def _full_probs(self, eta):
        """softmax([η, 0]) — the full (..., K) probability vector, reference class appended."""
        z = jnp.concatenate([eta, jnp.zeros_like(eta[..., :1])], axis=-1)
        return jnn.softmax(z, axis=-1)

    def sufficient_stats(self, y):
        """T(y) = one_hot(y) over the K-1 non-reference classes, all zeros for the reference. y: integer labels."""
        return jnn.one_hot(y, num_classes=self.num_classes - 1)  # Shape: (..., K-1)

    def log_partition(self, eta):
        """A(η) = logsumexp([η, 0]) for Categorical distribution (reference-class form)."""
        z = jnp.concatenate([eta, jnp.zeros_like(eta[..., :1])], axis=-1)
        return logsumexp(z, axis=-1, keepdims=True)  # Shape: (..., 1)

    def log_base_measure(self, y):
        """log h(y) = 0 for Categorical distribution."""
        # y holds integer labels, so the shape and dtype come from T(y) rather than y itself
        return jnp.zeros_like(self.sufficient_stats(y)[..., :1])  # Shape: (..., 1)

    def mean_params(self, eta):
        """μ = E[T(y)] = ∇_η A(η) = softmax([η, 0])[:-1], the probabilities of the K-1 non-reference classes."""
        return self._full_probs(eta)[..., :-1]  # Shape: (..., K-1)

    def fisher(self, eta):
        """
        I(η) = Cov[T(y)] = ∇²_η A(η) = diag(p) - p pᵀ, with p the K-1 non-reference probabilities. Positive
        definite, see the class docstring.
        """
        p = self.mean_params(eta)
        diag = p[..., :, None] * jnp.eye(self.num_classes - 1, dtype=p.dtype)
        return diag - p[..., :, None] * p[..., None, :]  # Shape: (..., K-1, K-1)

    def fisher_state(self, eta):
        """
        The Fisher F = diag(p) - p p^T per data point as a factor F = L L^T, stored as O(K) vectors (p, u, beta).

        With u = sqrt(p), F = diag(u) (I - u u^T) diag(u), and I - u u^T = S^2 for S = I - beta u u^T with
        beta = 1 / (1 + sqrt(p_ref)), as |u|^2 = 1 - p_ref. So L = diag(u) S. The products only need u and beta, so
        no (K-1, K-1) matrix is formed, and beta stays in [1/2, 1], so L is stable as p_ref -> 1.
        """
        probs = self._full_probs(eta)
        p, p_ref = probs[..., :-1], probs[..., -1:]
        return {"p": p, "u": jnp.sqrt(p), "beta": 1.0 / (1.0 + jnp.sqrt(p_ref))}

    def fvp(self, state, v):
        """F v = p * v - p (p^T v)."""
        p = state["p"]
        return p * v - p * jnp.sum(p * v, axis=-1, keepdims=True)

    def sqrt_fisher_vp(self, state, v):
        """L v = u * (v - beta u (u^T v))."""
        u, beta = state["u"], state["beta"]
        return u * (v - beta * u * jnp.sum(u * v, axis=-1, keepdims=True))

    def sqrt_fisher_T_vp(self, state, v):
        """L^T v = w - beta u (u^T w), with w = u * v."""
        u, beta = state["u"], state["beta"]
        w = u * v
        return w - beta * u * jnp.sum(u * w, axis=-1, keepdims=True)

    def mean_obs(self, eta):
        """E[y] for one-hot y: the K class probabilities softmax([η, 0]), the reference included."""
        return self._full_probs(eta)  # Shape: (..., K)

    def var_obs(self, eta):
        """
        Var[y_k] = p_k (1 - p_k) for one-hot y, over all K classes, the reference included.

        The diagonal of the covariance diag(p) - p pᵀ, kept as a vector like the other likelihoods, so that
        PosteriorEstimator.posterior_predictive combines it elementwise (law of total variance).
        """
        p = self.mean_obs(eta)
        return p * (1 - p)  # Shape: (..., K)
