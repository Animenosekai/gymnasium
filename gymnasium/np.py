"""
The NumPy/JAX abstraction layer.

This module provides a unified interface for numerical operations,
preferring JAX if available for operations like `grad` and `jit`,
otherwise falling back to NumPy.
"""

import os
import typing as pytyping
from typing import NoReturn

from numpy import seterr as _np_seterr

from gymnasium import typed as t

seterr = _np_seterr


def _load_numpy_symbols() -> None:
    import numpy as np

    for name in dir(np):
        if not name.startswith("_"):
            globals()[name] = getattr(np, name)


def _install_numpy_backend() -> None:
    global JAX, grad, jit
    _load_numpy_symbols()

    JAX = False

    def grad(
        *args: pytyping.Any,
        **kwargs: pytyping.Any,
    ) -> NoReturn:
        """
        Raise error as grad function requires JAX.

        Parameters
        ----------
        *args : Any
            Positional arguments.
        **kwargs : Any
            Keyword arguments.

        Raises
        ------
        NotImplementedError
            Always raised when JAX is not available.

        """
        msg = "The `grad` function requires JAX."
        raise NotImplementedError(msg)

    import warnings

    jit_warning_shown = False

    def jit(func: pytyping.Callable) -> pytyping.Callable:
        """
        Skip JIT compilation as it requires JAX.

        Parameters
        ----------
        func : Callable
            The function to (not) compile.

        Returns
        -------
        Callable
            The original function.

        """
        nonlocal jit_warning_shown
        if not jit_warning_shown:
            warnings.warn(
                "The `jit` function requires JAX. The JIT compilation is skipped.",
                stacklevel=2,
            )
            jit_warning_shown = True
        return func

    globals().update({"seterr": _np_seterr})


def _install_jax_backend() -> None:
    global JAX, grad, jit
    from jax import grad, jit

    _load_numpy_symbols()

    JAX = True
    globals().update({"seterr": _np_seterr})


_backend = os.environ.get("GYMNASIUM_BACKEND", "").strip().lower()

if _backend in {"", "auto"}:
    try:
        _install_jax_backend()
    except ImportError:
        _install_numpy_backend()
elif _backend == "jax":
    try:
        _install_jax_backend()
    except ImportError as exc:
        msg = "GYMNASIUM_BACKEND=jax requires JAX. Install gymnasium[jax]."
        raise ImportError(msg) from exc
elif _backend == "numpy":
    _install_numpy_backend()
else:
    msg = "Unsupported GYMNASIUM_BACKEND value. Use 'auto', 'numpy', or 'jax'."
    raise ValueError(msg)


# Setting the error level
# Only raise on serious errors; underflow is benign in neural networks
seterr(over="raise", invalid="raise", divide="raise")

# Type aliases exposed for annotation convenience
Tensor: pytyping.TypeAlias = t.Tensor
