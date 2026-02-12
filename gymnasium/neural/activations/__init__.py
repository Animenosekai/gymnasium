"""Activation functions for neural networks"""

from gymnasium.differentiable import DifferentiableFunction as ActivationFunction

from .arc_tangent import ArcTan, ArcTangent, Atan, atan
from .bent_identity import BentIdentity
from .binary_step import BinaryStep
from .elu import (
    ELU,
    SELU,
    ExponentialLinearUnit,
    ExponentialLU,
    ScaledExponentialLinearUnit,
    ScaledExponentialLU,
)
from .gelu import GELU, GaussianErrorLinearUnit, GaussianErrorLU
from .hyperbolic_tangent import (
    HyperbolicTangent,
    HyperbolicTangetExponential,
    TanH,
    Tanh,
    TanhE,
    TanhExp,
    TanhExponential,
    tanh,
)
from .identity import Identity, Linear
from .maxout import MaxOut, Maxout
from .radial_basis import RadialBasis
from .relu import (
    HardSwish,
    LeakyRectifiedLinearUnit,
    LeakyReLU,
    ParametricRectifiedLinearUnit,
    ParametricReLU,
    PReLU,
    RectifiedLinearUnit,
    RectifiedLinearUnit6,
    ReLU,
    ReLU6,
    SquaredRectifiedLinearUnit,
    SquaredReLU,
    SquareReLU,
)
from .serf import Serf
from .sigmoid import (
    HardSigmoid,
    Logistic,
    Sigmoid,
    SigmoidLinearUnit,
    SigmoidLU,
    SiLU,
    SoftStep,
    Swish,
)
from .soft_plus import Mish, ShiftedSoftPlus, SoftPlus
from .soft_sign import SoftSign
from .softmax import Softmax

__all__ = [
    "ActivationFunction",
    "ArcTan",
    "ArcTangent",
    "Atan",
    "atan",
    "BentIdentity",
    "BinaryStep",
    "ELU",
    "SELU",
    "ExponentialLinearUnit",
    "ExponentialLU",
    "GELU",
    "GaussianErrorLinearUnit",
    "GaussianErrorLU",
    "HardSigmoid",
    "HardSwish",
    "HyperbolicTangetExponential",
    "HyperbolicTangent",
    "Identity",
    "LeakyReLU",
    "LeakyRectifiedLinearUnit",
    "Linear",
    "Logistic",
    "MaxOut",
    "Maxout",
    "Mish",
    "ParametricReLU",
    "ParametricRectifiedLinearUnit",
    "PReLU",
    "RadialBasis",
    "ReLU",
    "ReLU6",
    "RectifiedLinearUnit",
    "RectifiedLinearUnit6",
    "ScaledExponentialLinearUnit",
    "ScaledExponentialLU",
    "Serf",
    "ShiftedSoftPlus",
    "Sigmoid",
    "SigmoidLinearUnit",
    "SigmoidLU",
    "SiLU",
    "Softmax",
    "SoftPlus",
    "SoftSign",
    "SoftStep",
    "SquaredReLU",
    "SquaredRectifiedLinearUnit",
    "SquareReLU",
    "Swish",
    "Tanh",
    "TanhE",
    "TanhExp",
    "TanhExponential",
    "TanH",
    "tanh",
]
