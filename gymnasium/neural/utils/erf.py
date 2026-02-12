"""
The Error Function (erf) implementation.

This module provides a numerical approximation of the error function
based on formula 7.1.26 from the Handbook of Mathematical Functions.
"""

from gymnasium import np
from gymnasium import typed as t

A1 = 0.254829592
A2 = -0.284496736
A3 = 1.421413741
A4 = -1.453152027
A5 = 1.061405429
P = 0.3275911


def erf(x: t.Tensor) -> t.Tensor:
    """
    Approximate the error function.

    Based on Handbook of Mathematical Functions, formula 7.1.26.

    Parameters
    ----------
    x : t.Tensor
        The input values.

    Returns
    -------
    t.Tensor
        The error function results.

    """
    # save the sign of x
    sign = np.sign(x)
    x = np.abs(x)
    # A&S formula 7.1.26
    t = 1.0 / (1.0 + P * x)
    y = 1.0 - ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t * np.exp(-x * x)
    return sign * y  # erf(-x) = -erf(x)
