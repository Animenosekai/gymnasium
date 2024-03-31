JAX = True
if JAX:
    from jax.numpy import (abs, absolute, arange, arctan, argmax, argsort,
                           array, atleast_1d, atleast_2d, cosh, dot, empty,
                           exp, finfo, log, max, mean, pad, pi, power, prod,
                           sign, sqrt, sum, tanh, vectorize, where, zeros,
                           zeros_like)
    from numpy import random, seterr
else:
    from numpy import (abs, absolute, arange, arctan, argmax, argsort, array,
                       atleast_1d, atleast_2d, cosh, dot, empty, exp, finfo,
                       log, max, mean, pad, pi, power, prod, random, seterr,
                       sign, sqrt, sum, tanh, vectorize, where, zeros,
                       zeros_like)
seterr(all="raise")

