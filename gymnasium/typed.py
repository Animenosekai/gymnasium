"""
Type definitions for the Gymnasium framework.

This module provides centralized type aliases for numerical tensors,
adaptive parameters, and other common types used across the codebase.
"""

from collections.abc import Callable
from typing import TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt

from gymnasium.state import StateType

T = TypeVar("T")
"A generic type"

CallableParameter: TypeAlias = Callable[[StateType], T]
"A callable parameter which changes its value in respect to the current state"

AdaptiveParameter: TypeAlias = T | CallableParameter[StateType, T]
"A parameter which can change its value if needed"

Number: TypeAlias = int | float | np.number
"Represents an arbitrary number"

Scalar: TypeAlias = Number
"Represents an arbitrary number"

# Arrays
Vector: TypeAlias = npt.NDArray[np.float64]
Tensor: TypeAlias = Vector
ScalarArray: TypeAlias = Vector
Array1D: TypeAlias = Vector
VectorArray: TypeAlias = npt.NDArray[np.float64]
Array2D: TypeAlias = VectorArray
VectorArrayArray: TypeAlias = npt.NDArray[np.float64]
Array3D: TypeAlias = VectorArrayArray
ArrayND: TypeAlias = npt.NDArray[np.float64]

# Constants
EPSILON: float = 1e-256
