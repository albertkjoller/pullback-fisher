"""Property checks for the Fisher information exposed by pullfish likelihoods.

All likelihoods here are exponential families in natural parameters (or the
Gaussian with known variance, which is quadratic in its mean), so the Fisher
information F(eta) must satisfy, per data point:

  1. F is symmetric positive definite.
  2. F = -d^2/d eta^2 log p(y | eta), and that Hessian does not depend on y.
  3. F = E_y[ score score^T ]  with  score = d/d eta log p(y | eta).
  4. F over a batch is the stack of per-point Fishers (no cross-talk).
  5. (Bernoulli) F = p(1-p) <= 1/4.

Assumed API (adjust the three helpers at the top if different):
  likelihood.fisher(eta)       -> (N, O, O), (N, O) diagonal, or (N*O, N*O)
  likelihood.log_prob(y, eta)  -> per-point log-probabilities, summable
  y encodings: Gaussian/Bernoulli (N, 1) floats; categorical (N,) int labels
"""

import jax
import jax.numpy as jnp
import pytest

from pullfish.likelihoods import BernoulliLikelihood, CategoricalLikelihood, ExponentialFamilyLikelihood, GaussianLikelihoodKnownVariance

NOISE_STD = 0.1
RTOL = 1e-6
ATOL = 1e-8


# --------------------------------------------------------------------------- #
# API adapters
# --------------------------------------------------------------------------- #


def fisher_blocks(likelihood, eta):
    """Per-point Fisher (N, O, O) from whatever layout likelihood.fisher returns."""
    N, O = eta.shape
    F = jnp.asarray(likelihood.fisher(eta))
    if F.shape == (N, O, O):
        return F
    if F.shape == (N, O):
        return jax.vmap(jnp.diag)(F)
    if F.shape == (N * O, N * O):
        return jnp.stack([F[n * O : (n + 1) * O, n * O : (n + 1) * O] for n in range(N)])
    raise ValueError(f"unrecognised Fisher shape {F.shape} for eta {eta.shape}")


def log_prob_point(likelihood, y_n, eta_n):
    """Scalar log p(y_n | eta_n) for a single data point (eta_n has shape (O,))."""
    return jnp.sum(likelihood.log_prob(y_n[None], eta_n[None]))


def enumerate_outcomes(name, C):
    """All possible y for one data point of a discrete likelihood, in the
    encoding log_prob expects. Returns an array with leading axis = outcomes."""
    if name == "bernoulli":
        return jnp.array([[0.0], [1.0]])  # (2, 1)
    if name == "categorical":
        return jnp.arange(C)  # (C,)
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #

CASES = [("gaussian", 1), ("bernoulli", 1), ("categorical", 3), ("categorical", 5)]
CASE_IDS = [f"{n}_C{c}" for n, c in CASES]


class Case:
    def __init__(self, name, C, N=7, seed=0):
        self.name = name
        self.C = C
        self.O = 1 if name in ("gaussian", "bernoulli") else C - 1
        self.N = N
        if name == "gaussian":
            self.likelihood = GaussianLikelihoodKnownVariance(NOISE_STD)
        elif name == "bernoulli":
            self.likelihood = BernoulliLikelihood()
        elif name == "categorical":
            self.likelihood = CategoricalLikelihood(num_classes=C)
        else:
            raise ValueError(name)
        key = jax.random.PRNGKey(seed)
        # Moderate logits so nothing saturates; keeps F well away from zero.
        self.eta = 1.5 * jax.random.normal(key, (N, self.O))
        self.F = fisher_blocks(self.likelihood, self.eta)

    @property
    def discrete(self):
        return self.name in ("bernoulli", "categorical")

    def some_y(self, key):
        """A valid observation batch of shape expected by log_prob."""
        if self.name == "gaussian":
            return self.eta + NOISE_STD * jax.random.normal(key, self.eta.shape)
        if self.name == "bernoulli":
            return jax.random.bernoulli(key, 0.5, (self.N, 1)).astype(self.eta.dtype)
        return jax.random.randint(key, (self.N,), 0, self.C)


@pytest.fixture(scope="module", params=CASES, ids=CASE_IDS)
def case(request):
    return Case(*request.param)


# --------------------------------------------------------------------------- #
# 1. symmetric positive definite
# --------------------------------------------------------------------------- #


def test_fisher_shape(case):
    assert case.F.shape == (case.N, case.O, case.O)


def test_fisher_is_symmetric(case):
    assert jnp.allclose(case.F, jnp.swapaxes(case.F, 1, 2), rtol=RTOL, atol=ATOL)


def test_fisher_is_positive_definite(case):
    w = jnp.linalg.eigvalsh(case.F)  # (N, O)
    assert jnp.all(w > 0.0), f"min eigenvalue {w.min()}"


# --------------------------------------------------------------------------- #
# 2. F = -Hessian of log_prob, independent of y
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fisher_equals_negative_hessian(case, seed):
    y = case.some_y(jax.random.PRNGKey(seed))

    def neg_hess(y_n, eta_n):
        return -jax.hessian(lambda e: log_prob_point(case.likelihood, y_n, e))(eta_n)

    H = jax.vmap(neg_hess)(y, case.eta)  # (N, O, O)
    assert jnp.allclose(H, case.F, rtol=RTOL, atol=ATOL)


def test_observed_information_is_independent_of_y(case):
    # In natural parameters the observed information -d^2 log p / d eta^2 does
    # not depend on y. Compare across two different observation batches.
    y1 = case.some_y(jax.random.PRNGKey(10))
    y2 = case.some_y(jax.random.PRNGKey(11))
    assert not jnp.array_equal(y1, y2), "need distinct y batches for this test"

    def neg_hess(y_n, eta_n):
        return -jax.hessian(lambda e: log_prob_point(case.likelihood, y_n, e))(eta_n)

    H1 = jax.vmap(neg_hess)(y1, case.eta)
    H2 = jax.vmap(neg_hess)(y2, case.eta)
    assert jnp.allclose(H1, H2, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# 3. F = E_y[ score score^T ]  (and E_y[score] = 0)
# --------------------------------------------------------------------------- #


def test_fisher_equals_score_covariance_discrete(case):
    if not case.discrete:
        pytest.skip("exact enumeration only for discrete likelihoods")
    outcomes = enumerate_outcomes(case.name, case.C)  # (M, ...)

    def per_point(eta_n):
        lp = jax.vmap(lambda y: log_prob_point(case.likelihood, y, eta_n))(outcomes)
        p = jnp.exp(lp)  # (M,)
        score = jax.vmap(lambda y: jax.grad(lambda e: log_prob_point(case.likelihood, y, e))(eta_n))(outcomes)  # (M, O)
        mean_score = jnp.einsum("m,mo->o", p, score)
        cov = jnp.einsum("m,mo,mp->op", p, score, score)
        return jnp.sum(p), mean_score, cov

    total_p, mean_score, cov = jax.vmap(per_point)(case.eta)
    assert jnp.allclose(total_p, 1.0, rtol=RTOL, atol=ATOL), "outcomes don't sum to 1"
    assert jnp.allclose(mean_score, 0.0, atol=1e-8)
    assert jnp.allclose(cov, case.F, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# 4. batching: no cross-talk between data points
# --------------------------------------------------------------------------- #


def test_fisher_is_pointwise(case):
    per_point = jnp.stack([fisher_blocks(case.likelihood, case.eta[n : n + 1])[0] for n in range(case.N)])
    assert jnp.allclose(per_point, case.F, rtol=RTOL, atol=ATOL)


def test_fisher_respects_permutation(case):
    perm = jnp.array([3, 0, 6, 1, 5, 2, 4])[: case.N]
    F_perm = fisher_blocks(case.likelihood, case.eta[perm])
    assert jnp.allclose(F_perm, case.F[perm], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# 5. likelihood-specific closed forms and bounds
# --------------------------------------------------------------------------- #


def test_bernoulli_fisher_bound_and_symmetry():
    lik = BernoulliLikelihood()
    eta = jnp.linspace(-8.0, 8.0, 41)[:, None]
    F = fisher_blocks(lik, eta)[:, 0, 0]
    assert jnp.all(F <= 0.25 + 1e-12)
    assert jnp.isclose(F[20], 0.25, rtol=RTOL)  # eta = 0 exactly
    assert jnp.allclose(F, F[::-1], rtol=RTOL, atol=ATOL)  # even in eta
    # strictly decreasing away from 0
    assert jnp.all(jnp.diff(F[20:]) < 0)


def test_gaussian_fisher_is_constant():
    lik = GaussianLikelihoodKnownVariance(NOISE_STD)
    eta = jnp.linspace(-5.0, 5.0, 11)[:, None]
    F = fisher_blocks(lik, eta)
    assert jnp.allclose(F, F[0], rtol=RTOL, atol=ATOL), F
    # assert jnp.allclose(F[:, 0, 0], 1.0 / NOISE_STD ** 2, rtol=RTOL)


def test_categorical_fisher_two_classes_matches_bernoulli():
    # With C = 2 the minimal categorical parametrisation is exactly a Bernoulli
    # with logit eta, so the two Fishers must agree.
    cat = CategoricalLikelihood(num_classes=2)
    ber = BernoulliLikelihood()
    eta = jnp.linspace(-4.0, 4.0, 9)[:, None]
    assert jnp.allclose(fisher_blocks(cat, eta), fisher_blocks(ber, eta), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# 6. Fisher products: fvp = F v and sqrt_fisher_vp / sqrt_fisher_T_vp factor F = L L^T
# --------------------------------------------------------------------------- #


def _product_matrix(fn, N, O):
    """Materialize the per-point (N, O, O) blocks of a block-diagonal linear map (N, O) -> (N, O)."""
    basis = jnp.eye(O)  # column j = e_j for every data point
    cols = jax.vmap(lambda e: fn(jnp.broadcast_to(e, (N, O))))(basis)  # (O, N, O)
    return jnp.transpose(cols, (1, 2, 0))  # (N, O, O)


def _product_cases():
    from pullfish.likelihoods import GaussianLikelihoodUnknownVariance

    key = jax.random.PRNGKey(0)
    cases = [(f"{n}_C{c}", Case(n, c).likelihood, Case(n, c).eta) for n, c in CASES]
    cases.append(("categorical_C50", CategoricalLikelihood(50), 2.0 * jax.random.normal(key, (7, 49))))
    # the unknown-variance Gaussian uses the default (dense block) products; eta2 must be negative
    eta = jnp.stack([jax.random.normal(key, (7,)), -0.5 - jax.random.uniform(key, (7,))], axis=-1)
    cases.append(("gaussian_unknown_var", GaussianLikelihoodUnknownVariance(), eta))
    return cases


PRODUCT_CASES = _product_cases()


@pytest.mark.parametrize("name,lik,eta", PRODUCT_CASES, ids=[c[0] for c in PRODUCT_CASES])
def test_fvp_matches_dense_fisher(name, lik, eta):
    state = lik.fisher_state(eta)
    F = _product_matrix(lambda v: lik.fvp(state, v), *eta.shape)
    assert jnp.allclose(F, fisher_blocks(lik, eta), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name,lik,eta", PRODUCT_CASES, ids=[c[0] for c in PRODUCT_CASES])
def test_sqrt_fisher_factors_fisher(name, lik, eta):
    state = lik.fisher_state(eta)
    L = _product_matrix(lambda v: lik.sqrt_fisher_vp(state, v), *eta.shape)
    LT = _product_matrix(lambda v: lik.sqrt_fisher_T_vp(state, v), *eta.shape)
    assert jnp.allclose(LT, jnp.swapaxes(L, 1, 2), rtol=RTOL, atol=ATOL)  # the two products are transposes
    assert jnp.allclose(L @ LT, fisher_blocks(lik, eta), rtol=RTOL, atol=ATOL)  # L L^T = F


def test_categorical_sqrt_fisher_is_stable_when_reference_class_dominates():
    lik = CategoricalLikelihood(4)
    eta = jnp.full((2, 3), -40.0)  # p_ref -> 1, all other p -> ~1e-18
    state = lik.fisher_state(eta)
    v = jnp.ones_like(eta)
    assert jnp.all(jnp.isfinite(lik.sqrt_fisher_vp(state, v)))
    assert jnp.all(jnp.isfinite(lik.sqrt_fisher_T_vp(state, v)))


# --------------------------------------------------------------------------- #
# the base class's autodiff defaults match the closed forms that override them
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name,lik,eta", PRODUCT_CASES, ids=[c[0] for c in PRODUCT_CASES])
def test_autodiff_mean_params_matches_closed_form(name, lik, eta):
    mu = ExponentialFamilyLikelihood.mean_params(lik, eta)  # the base class's default, bypassing the override
    assert jnp.allclose(mu, jnp.reshape(lik.mean_params(eta), mu.shape), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name,lik,eta", PRODUCT_CASES, ids=[c[0] for c in PRODUCT_CASES])
def test_autodiff_fisher_matches_closed_form(name, lik, eta):
    F = ExponentialFamilyLikelihood.fisher(lik, eta)  # (N, P, P), the base class's default
    assert jnp.allclose(F, fisher_blocks(lik, eta), rtol=RTOL, atol=ATOL)
