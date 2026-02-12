JAX = False
if JAX:
    from jax import grad, jit
    from jax.numpy import (abs, absolute, arange, arctan, argmax, argsort,
                           array, atleast_1d, atleast_2d, cosh, dot, empty,
                           exp, finfo, log, max, mean, pad, pi, power, prod,
                           sign, sqrt, sum, tanh, vectorize, where, zeros,
                           zeros_like)
    from numpy import random, seterr
else:  # type: ignore
    from numpy import (abs, absolute, arange, arctan, argmax, argsort, array,
                       atleast_1d, atleast_2d, cosh, dot, empty, exp, finfo,
                       log, max, mean, pad, pi, power, prod, random, seterr,
                       sign, sqrt, sum, tanh, vectorize, where, zeros,
                       zeros_like) # type: ignore

    def grad(*args, **kwargs): # type: ignore
        """
        Parameters
        ----------
        args
        kwargs

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError("The `grad` function requires JAX.")

    import warnings

    JIT_WARNING_SHOWED = False
    
    def jit(func): # type: ignore
        """
        Parameters
        ----------
        func
        """
        global JIT_WARNING_SHOWED
        if not JIT_WARNING_SHOWED:
            warnings.warn(
                "The `jit` function requires JAX. The JIT compilation is skipped."
            )
            JIT_WARNING_SHOWED = True
        return func

    del warnings  # We don't need it anymore
# Setting the error level
seterr(all="raise")

