"""Shared test setup: the tests compare against dense float64 references, so they run in double precision."""

import jax

jax.config.update("jax_enable_x64", True)
