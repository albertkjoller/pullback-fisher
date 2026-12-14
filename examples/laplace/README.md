# Laplace examples

The Laplace approximation is a Gaussian centred at the trained parameters, with the pullback Fisher metric at those
parameters as its precision.

| Script | What it shows |
|---|---|
| [`logistic.py`](logistic.py) | Logistic regression on the blobs data: the approximation against the exact posterior on a grid, with both KL divergences. |

Run them as modules from the repository root (so they can import the shared `examples/common.py`), with the
`examples` extra installed:

    uv sync --extra examples
    uv run python -m examples.laplace.logistic

The scripts share their command-line flags (`--help` lists them): `--prior-precision` and `--seed`, and the
approximation (`--samples`, `--decomposition`, `--rank`). Figures are written to `examples/laplace/figures/`. The flags
and the grid helpers of these examples are in [`cli.py`](cli.py).
