import typing

import numpy
import numpy.typing as npt

from gymnasium.state import StateType

T = typing.TypeVar("T")
"A generic type"
CallableParameter = typing.Callable[[StateType], T]
"A callable parameter which changes its value in repect to the current state"
AdaptiveParameter = typing.Union[T, CallableParameter[StateType, T]]
"A parameter which can change its value if needed"
Number = typing.Union[int, float, numpy.number]
"Represents an arbitrary number"
Scalar = Number
"Represents an arbitrary number"
# Arrays
# Note: mypy doesn't like using chained assignements
Vector = npt.NDArray[numpy.number]
Tensor = Vector
ScalarArray = Vector
Array1D = Vector
VectorArray = npt.NDArray[numpy.number]
Array2D = VectorArray
VectorArrayArray = npt.NDArray[numpy.number]
Array3D = VectorArrayArray
ArrayND = npt.NDArray[numpy.number]

# Constants
EPSILON = 1e-256
