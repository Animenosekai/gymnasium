from typing import NoReturn

try:
    from jax import grad, jit
    from numpy import *
    from numpy import seterr

    JAX = True
except ImportError:
    from numpy import *
    from numpy import seterr  # type: ignore

    JAX = False

    def grad(*args, **kwargs) -> NoReturn:  # type: ignore
        """Parameters
        ----------

        Args:
        kwargs

        Raises:
        ------
        NotImplementedError

        """
        msg = "The `grad` function requires JAX."
        raise NotImplementedError(msg)

    import warnings

    JIT_WARNING_SHOWED = False

    def jit(func):  # type: ignore
        """Parameters
        ----------
        func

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
seterr(all="raise")
