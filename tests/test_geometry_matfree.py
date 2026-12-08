import dataclasses
import itertools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree

from pullfish.geometry import PullbackManifold, materialize_metric
from pullfish.likelihoods import BernoulliLikelihood, CategoricalLikelihood, GaussianLikelihoodKnownVariance

# Double precision keeps the tolerances honest, especially for log-dets.

NOISE_STD = 0.1
PRIOR_PRECISION = 1.0
RTOL = 1e-6
ATOL = 1e-8

# Powers supported by the underdetermined (Woodbury) branch of metric_power_v.
UNDERDETERMINED_POWERS = {-1.0, -0.5, 0.5}


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def linear_model(params, X):
    return X @ params["w"]


def init_mlp(key, sizes: Sequence[int]):
    layers = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, (d_in, d_out) in zip(keys, itertools.pairwise(sizes), strict=True):
        layers.append({"W": jax.random.normal(k, (d_in, d_out)) / jnp.sqrt(d_in), "b": jnp.zeros((d_out,))})
    return layers


def make_mlp(activation: Callable = jax.nn.silu):
    def mlp_model(params, X):
        h = X
        for layer in params[:-1]:
            h = activation(h @ layer["W"] + layer["b"])
        last = params[-1]
        return h @ last["W"] + last["b"]

    return mlp_model


# --------------------------------------------------------------------------- #
# Independent dense reference
# --------------------------------------------------------------------------- #


def dense_jacobian(predict_fn, theta, X):
    """J of shape (N*O, K): d predict_fn(theta, X).ravel() / d theta."""
    J = jax.jacobian(lambda t: predict_fn(t, X))(theta)  # (N, O, K)
    return J.reshape(-1, J.shape[-1])


def dense_fisher(likelihood, eta):
    """Block-diagonal Fisher (N*O, N*O) of the likelihood w.r.t. eta (N, O).

    Queries the likelihood class for its Fisher and accepts any of:
      (N, O, O)      per-point blocks
      (N, O)         per-point diagonal
      (N*O, N*O)     already assembled
    """
    N, O = eta.shape
    F = jnp.asarray(likelihood.fisher(eta))  # <- adjust name if needed
    if F.shape == (N * O, N * O):
        return F
    if F.shape == (N, O, O):
        return jax.scipy.linalg.block_diag(*F)
    if F.shape == (N, O):
        return jnp.diag(F.ravel())
    raise ValueError(f"unrecognised Fisher shape {F.shape} for eta {eta.shape}")


def dense_metric(predict_fn, likelihood, theta, X, prior_precision):
    J = dense_jacobian(predict_fn, theta, X)
    F = dense_fisher(likelihood, predict_fn(theta, X))
    return prior_precision * jnp.eye(theta.size) + J.T @ F @ J


# --------------------------------------------------------------------------- #
# Cases: (name, likelihood, kind, N, D, C, hidden_sizes)
#   likelihood "gaussian"    -> C must be 1; model outputs 1,     residuals = N
#   likelihood "bernoulli"   -> C must be 1; model outputs 1,     residuals = N
#   likelihood "categorical" -> C = num_classes; model outputs C-1, residuals = N*(C-1)
# --------------------------------------------------------------------------- #

CASES = [
    # Gaussian, single output
    ("gauss_linear_over", "gaussian", "linear", 50, 3, 1, None),  # K=3,   R=50
    ("gauss_linear_under", "gaussian", "linear", 2, 6, 1, None),  # K=6,   R=2
    ("gauss_mlp_over", "gaussian", "mlp", 200, 2, 1, [4]),  # K=17,  R=200
    ("gauss_mlp_under", "gaussian", "mlp", 3, 2, 1, [8, 8]),  # K=105, R=3
    # Bernoulli, single logit
    ("bern_linear_over", "bernoulli", "linear", 50, 3, 1, None),  # K=3,   R=50
    ("bern_linear_under", "bernoulli", "linear", 2, 6, 1, None),  # K=6,   R=2
    ("bern_mlp_over", "bernoulli", "mlp", 200, 2, 1, [4]),  # K=17,  R=200
    ("bern_mlp_under", "bernoulli", "mlp", 3, 2, 1, [8, 8]),  # K=105, R=3
    # Categorical, multi-output (logits)
    ("cat_linear_over", "categorical", "linear", 60, 3, 3, None),  # K=6,   R=120
    ("cat_linear_under", "categorical", "linear", 2, 5, 3, None),  # K=10,  R=4
    ("cat_mlp_over", "categorical", "mlp", 200, 2, 3, [4]),  # K=22,  R=400
    ("cat_mlp_under", "categorical", "mlp", 4, 3, 4, [6]),  # K=45,  R=12
]
CASE_IDS = [c[0] for c in CASES]
DECOMPOSITIONS = ["svd", "eigh"]
PER_EXAMPLE = [True, False]


class Case:
    """Container for one test setup."""

    def __init__(self, name, lik, kind, N, D, C, hidden, decomposition="svd", per_example=True, seed=0):
        self.name = name
        key = jax.random.PRNGKey(seed)
        k_x, k_theta, k_init, k_v = jax.random.split(key, 4)

        self.X = jax.random.normal(k_x, (N, D))

        if lik == "gaussian":
            assert C == 1, "Gaussian likelihood is single-output"
            self.likelihood = GaussianLikelihoodKnownVariance(NOISE_STD)
            O = 1
        elif lik == "bernoulli":
            assert C == 1, "Bernoulli likelihood is single-logit"
            self.likelihood = BernoulliLikelihood()
            O = 1
        elif lik == "categorical":
            assert C >= 2, "categorical needs at least two classes"
            self.likelihood = CategoricalLikelihood(num_classes=C)
            O = C - 1  # minimal logit parametrisation
        else:
            raise ValueError(lik)
        self.R = N * O  # effective number of residuals

        if kind == "linear":
            template = {"w": jnp.zeros((D, O))}
            model_fn = linear_model
        elif kind == "mlp":
            template = init_mlp(k_init, [D, *hidden, O])
            model_fn = make_mlp()
        else:
            raise ValueError(kind)

        theta0, unravel = ravel_pytree(template)
        self.predict_fn = lambda theta, X: model_fn(unravel(theta), X)
        self.K = theta0.size

        # Random (untrained) point on the manifold; nothing here needs MAP.
        self.theta = theta0 + 0.5 * jax.random.normal(k_theta, (self.K,))
        self.manifold = PullbackManifold(
            predict_fn=self.predict_fn,
            likelihood=self.likelihood,
            prior_precision=PRIOR_PRECISION,
            decomposition=decomposition,
            per_example=per_example,
        )
        self.geo = self.manifold.get_local_geometry(self.theta, self.X)
        self.v = jax.random.normal(k_v, (self.K,))

        # Materialized G, independent of pullfish's Jv / JTv.
        self.G = dense_metric(self.predict_fn, self.likelihood, self.theta, self.X, PRIOR_PRECISION)
        self.G_from_matvecs = materialize_metric(self.geo)

    @property
    def underdetermined(self):
        return self.R < self.K

    def materialize_power(self, power):
        """Dense matrix S with S @ v == geo.metric_power_v(v, power), via basis vectors."""
        return jax.vmap(lambda e_i: self.geo.metric_power_v(e_i, power=power))(jnp.eye(self.K)).T


@pytest.fixture(scope="module", params=PER_EXAMPLE, ids=["per_example", "batched"])
def per_example(request):
    return request.param


@pytest.fixture(scope="module", params=DECOMPOSITIONS)
def decomposition(request):
    return request.param


@pytest.fixture(scope="module", params=CASES, ids=CASE_IDS)
def case(request, decomposition, per_example):
    return Case(*request.param, decomposition=decomposition, per_example=per_example)


def dense_matrix_power(G, power):
    """Reference G^power for symmetric positive-definite G via eigh."""
    w, U = jnp.linalg.eigh(G)
    return (U * w**power) @ U.T


def skip_if_unsupported(case, power):
    if case.underdetermined and power not in UNDERDETERMINED_POWERS:
        pytest.skip(f"underdetermined metric_power_v only supports {sorted(UNDERDETERMINED_POWERS)}")


# --------------------------------------------------------------------------- #
# Sanity checks on the materialized reference itself
# --------------------------------------------------------------------------- #


def test_case_regimes_are_as_intended(case):
    expected = "under" in case.name
    assert case.underdetermined == expected, f"{case.name}: K={case.K}, R={case.R}"


def test_dense_G_is_symmetric_positive_definite(case):
    G = case.G
    assert jnp.allclose(G, G.T, rtol=RTOL, atol=ATOL)
    w = jnp.linalg.eigvalsh(G)
    # G = prior_precision * I + J^T J  =>  every eigenvalue >= prior_precision
    assert jnp.all(w >= PRIOR_PRECISION - 1e-8)
    # J^T F J has rank <= min(K, R) with R the effective residual count, so
    # in the underdetermined case at least K - R eigenvalues of G equal
    # prior_precision exactly.
    n_prior_only = int(jnp.sum(jnp.isclose(w, PRIOR_PRECISION, rtol=1e-8, atol=1e-8)))
    assert n_prior_only >= max(case.K - case.R, 0)
    # Check the materialized G from matvecs matches the dense reference.
    assert jnp.allclose(case.G_from_matvecs, G, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# metric_v
# --------------------------------------------------------------------------- #


def test_metric_v_matches_dense(case):
    out = case.geo.metric_v(case.v)
    assert out.shape == case.v.shape
    assert jnp.allclose(out, case.G @ case.v, rtol=RTOL, atol=ATOL)


def test_metric_v_is_linear(case):
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    a = jax.random.normal(k1, (case.K,))
    b = jax.random.normal(k2, (case.K,))
    lhs = case.geo.metric_v(2.0 * a - 3.0 * b)
    rhs = 2.0 * case.geo.metric_v(a) - 3.0 * case.geo.metric_v(b)
    assert jnp.allclose(lhs, rhs, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# metric_power: integer powers must match the dense matrix power exactly
# --------------------------------------------------------------------------- #


def test_metric_power_inverse_matches_solve(case):
    out = case.geo.metric_power_v(case.v, power=-1.0)
    ref = jnp.linalg.solve(case.G, case.v)
    assert out.shape == case.v.shape, (1, case.name)
    assert jnp.allclose(out, ref, rtol=RTOL, atol=ATOL), (2, case.name)


@pytest.mark.parametrize("power", [-1.0, 1.0, 2.0])
def test_metric_power_integer_matches_eigh(case, power):
    skip_if_unsupported(case, power)
    out = case.geo.metric_power_v(case.v, power=power)
    ref = dense_matrix_power(case.G, power) @ case.v
    assert jnp.allclose(out, ref, rtol=1e-5, atol=1e-7)


def test_metric_power_inverse_roundtrips_with_metric_v(case):
    # Pure matrix-free check: G^{-1} (G v) == v
    out = case.geo.metric_power_v(case.geo.metric_v(case.v), power=-1.0)
    assert jnp.allclose(out, case.v, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# log-determinants
# --------------------------------------------------------------------------- #


def test_log_det_metric_matches_slogdet(case):
    sign, ref = jnp.linalg.slogdet(case.G)
    assert sign > 0
    out = case.geo.log_det_metric()
    assert jnp.ndim(out) == 0
    assert jnp.isclose(out, ref, rtol=RTOL, atol=1e-7)


# --------------------------------------------------------------------------- #
# A = L^T J: per-data-point and whole-batch constructions agree with the dense reference
# --------------------------------------------------------------------------- #


def test_whitened_jacobian_matches_dense(case):
    J = dense_jacobian(case.predict_fn, case.theta, case.X)  # (O, K)
    G_data = J.T @ dense_fisher(case.likelihood, case.predict_fn(case.theta, case.X)) @ J
    A = case.geo.whitened_jacobian()
    assert A.shape == (case.R, case.K)
    assert jnp.allclose(A.T @ A, G_data, rtol=RTOL, atol=ATOL)  # A^T A = J^T F J


def test_whitened_jacobian_per_example_equals_batched(case):
    other = dataclasses.replace(case.manifold, per_example=not case.manifold.per_example)
    A_other = other.get_local_geometry(case.theta, case.X).whitened_jacobian()
    assert jnp.allclose(case.geo.whitened_jacobian(), A_other, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("gram_batch_size", [1, 3])
def test_matfree_gram_matches_materialized(case, gram_batch_size):
    # chunked Gram (never holding A) equals A A^T; batch size 3 need not divide N or O
    gram = case.geo.whitened_gram(gram_batch_size)
    A = case.geo.whitened_jacobian()
    assert jnp.allclose(gram, A @ A.T, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("gram_batch_size", [None, 3])
def test_eigh_gram_batch_size_gives_same_metric(case, gram_batch_size):
    # the decomposition built from the matrix-free Gram gives the same metric as the default
    m = dataclasses.replace(case.manifold, decomposition="eigh", gram_batch_size=gram_batch_size)
    G = materialize_metric(m.get_local_geometry(case.theta, case.X))
    assert jnp.allclose(G, materialize_metric(case.geo), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# decomposition="lanczos": the low-rank metric G_r = a I + V_r Lambda_r V_r^T
# --------------------------------------------------------------------------- #


def lanczos_geo(case, rank):
    if case.manifold.decomposition != "eigh" or not case.manifold.per_example:
        pytest.skip("Lanczos does not depend on these options; run once per case")
    n = min(case.R, case.K)
    m = dataclasses.replace(case.manifold, decomposition="lanczos", rank=rank, lanczos_matvecs=n)  # exact Krylov space
    return m.get_local_geometry(case.theta, case.X)


def dense_truncated_metric(case, rank):
    """G_r from a dense eigh of the GGN, keeping its top `rank` eigenpairs."""
    lam, V = jnp.linalg.eigh(case.G - PRIOR_PRECISION * jnp.eye(case.K))
    lam, V = lam[-rank:], V[:, -rank:]
    return PRIOR_PRECISION * jnp.eye(case.K) + (V * lam) @ V.T


def test_lanczos_full_rank_matches_dense(case):
    geo = lanczos_geo(case, rank=min(case.R, case.K))
    for power in (-1.0, -0.5, 0.5, 1.0):
        S = jax.vmap(lambda e, power=power: geo.metric_power_v(e, power=power))(jnp.eye(case.K)).T
        assert jnp.allclose(S, dense_matrix_power(case.G, power), rtol=1e-5, atol=1e-6), power
    assert jnp.allclose(geo.log_det_metric(), jnp.linalg.slogdet(case.G)[1], rtol=1e-6, atol=1e-6)


def test_lanczos_low_rank_matches_truncated_dense(case):
    rank = max(1, min(case.R, case.K) // 2)
    geo = lanczos_geo(case, rank=rank)
    G_r = dense_truncated_metric(case, rank)
    assert geo.eigvals.shape == (rank,) and geo.eigvecs_left.shape == (case.R, rank)
    for power in (-1.0, -0.5, 0.5, 1.0):
        S = jax.vmap(lambda e, power=power: geo.metric_power_v(e, power=power))(jnp.eye(case.K)).T
        assert jnp.allclose(S, dense_matrix_power(G_r, power), rtol=1e-5, atol=1e-6), power
    assert jnp.allclose(geo.log_det_metric(), jnp.linalg.slogdet(G_r)[1], rtol=1e-6, atol=1e-6)
