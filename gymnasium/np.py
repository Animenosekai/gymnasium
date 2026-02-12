"""
The NumPy/JAX abstraction layer.

This module provides a unified interface for numerical operations,
preferring JAX if available for operations like `grad` and `jit`,
otherwise falling back to NumPy.
"""

import typing as pytyping
from typing import NoReturn

from gymnasium import typed as t

try:
    from jax import grad, jit
    from numpy import *
    from numpy import seterr

    JAX = True
except ImportError:
    from numpy import *
    from numpy import seterr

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

    JIT_WARNING_SHOWED = False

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
        global JIT_WARNING_SHOWED
        if not JIT_WARNING_SHOWED:
            warnings.warn(
                "The `jit` function requires JAX. The JIT compilation is skipped.",
                stacklevel=2,
            )
            JIT_WARNING_SHOWED = True
        return func


# Setting the error level
# Only raise on serious errors; underflow is benign in neural networks
seterr(over="raise", invalid="raise", divide="raise")

# Type aliases exposed for annotation convenience
Tensor: pytyping.TypeAlias = t.Tensor
