# Laplace examples

The Laplace approximation is a Gaussian centred at the trained parameters, with the pullback Fisher metric at those
parameters as its precision. The wrapped Laplace approximation maps the same Gaussian onto the parameter manifold with an
approximate exponential map, so its density follows the posterior's curvature away from the trained parameters, where
the Laplace approximation is a fixed ellipse. The wrapped Laplace approximation is from Hartmann et al.; see
[Citing](#citing) below.

For nonlinear models such as neural networks, the approximate log map is only invertible near the trained parameters,
and the exponential map can fail for draws far from them, more often with a weak prior. Failed draws are flagged in
`diagnostics["failed"]` of `sample(..., return_diagnostics=True)`.

| Script | What it shows |
|---|---|
| [`toy_densities.py`](toy_densities.py) | The squiggle and Rosenbrock targets of Figure 4 in Hartmann et al.: the wrapped Laplace approximation is exact there, the Laplace approximation is not. |
| [`logistic.py`](logistic.py) | Logistic regression on the blobs data: both approximations against the exact posterior on a grid, with both KL divergences. |

Run them as modules from the repository root (so they can import the shared `examples/common.py`), with the
`examples` extra installed:

    uv sync --extra examples
    uv run python -m examples.laplace.logistic

The scripts share their command-line flags (`--help` lists them): `--prior-precision` and `--seed`, and the
approximations (`--samples`, `--decomposition`, `--rank`). Figures are written to `examples/laplace/figures/`. The flags
and the grid helpers of these examples are in [`cli.py`](cli.py).

## Citing

The wrapped Laplace approximation (`Wrapped(LaplaceApproximation(...))`) is from Hartmann et al., *Beyond Laplace:
Closed-form wrapped Gaussian posterior approximations on statistical manifolds*
([arXiv:2607.01909](https://arxiv.org/abs/2607.01909)). If you use it, cite that paper.

```bibtex
@article{hartmann2026beyond,
  title={Beyond Laplace: Closed-form wrapped Gaussian posterior approximations on statistical manifolds},
  author={Hartmann, Marcelo and Hau, Luu Hoang Phuc and Mallasto, Anton and Jacobsen, Albert Kj{\o}ller and Arvanitidis, Georgios and Hauberg, S{\o}ren and Rue, H{\aa}vard and Girolami, Mark},
  journal={arXiv preprint arXiv:2607.01909},
  year={2026}
}
```