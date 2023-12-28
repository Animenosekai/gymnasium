"""
Constants
=========
This module contains a number of constants.

Note
----
Python uses the IEEE Standard for Binary Floating-Point for Arithmetic (IEEE 754).
This means that Not a Number (nan) is not equivalent to infinity (inf).
Also that positive infinity (PINF) is not equivalent to negative infinity (NINF).
But infinity (inf) is equivalent to positive infinity (PINF).
"""

# Infinity
inf: float = float("inf")
"""IEEE 754 floating point representation of (positive) infinity."""

## Aliases
infty: float = inf
"""IEEE 754 floating point representation of (positive) infinity. Alias for `inf`"""
Inf: float = inf
"""IEEE 754 floating point representation of (positive) infinity. Alias for `inf`"""
Infinity: float = inf
"""IEEE 754 floating point representation of (positive) infinity. Alias for `inf`"""
PINF: float = inf
"""IEEE 754 floating point representation of (positive) infinity. Alias for `inf`"""
NINF: float = -inf
"IEEE 754 floating point representation of negative infinity."

# NaN
nan: float = float("nan")
"IEEE 754 floating point representation of Not a Number (NaN)."

## Alias
NaN: float = nan
"IEEE 754 floating point representation of Not a Number (NaN). Alias for `nan`"

# Zero
PZERO: float = 0.0
"IEEE 754 floating point representation of positive zero."
NZERO: float = -PZERO
"IEEE 754 floating point representation of negative zero."

# Euler
e: float = 2.71828182845904523536028747135266249775724709369995
"""
Euler's number, base of natural logarithms, Napier's constant.
Refer to https://en.wikipedia.org/wiki/E_%28mathematical_constant%29

Note: This is approximately 2.71828182845904523536028747135266249775724709369995
"""
euler_gamma: float = 0.5772156649015328606065120900824024310421
"""
Euler-Mascheroni constant.
Refer to https://en.wikipedia.org/wiki/Euler%27s_constant

Note: This is approximately 0.5772156649015328606065120900824024310421
"""

# None
newaxis: None = None
"""A convenient alias for None, useful for indexing arrays."""

# Pi
pi: float = 3.1415926535897932384626433
"""
Ratio of a circle's circumference to its diameter.
Refer to https://en.wikipedia.org/wiki/Pi

Note: This is approximately 3.1415926535897932384626433
"""
