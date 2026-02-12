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
    "ELU",
    "GELU",
    "SELU",
    "ActivationFunction",
    "ArcTan",
    "ArcTangent",
    "Atan",
    "BentIdentity",
    "BinaryStep",
    "ExponentialLU",
    "ExponentialLinearUnit",
    "GaussianErrorLU",
    "GaussianErrorLinearUnit",
    "HardSigmoid",
    "HardSwish",
    "HyperbolicTangent",
    "HyperbolicTangetExponential",
    "Identity",
    "LeakyReLU",
    "LeakyRectifiedLinearUnit",
    "Linear",
    "Logistic",
    "MaxOut",
    "Maxout",
    "Mish",
    "PReLU",
    "ParametricReLU",
    "ParametricRectifiedLinearUnit",
    "RadialBasis",
    "ReLU",
    "ReLU6",
    "RectifiedLinearUnit",
    "RectifiedLinearUnit6",
    "ScaledExponentialLU",
    "ScaledExponentialLinearUnit",
    "Serf",
    "ShiftedSoftPlus",
    "SiLU",
    "Sigmoid",
    "SigmoidLU",
    "SigmoidLinearUnit",
    "SoftPlus",
    "SoftSign",
    "SoftStep",
    "Softmax",
    "SquareReLU",
    "SquaredReLU",
    "SquaredRectifiedLinearUnit",
    "Swish",
    "TanH",
    "Tanh",
    "TanhE",
    "TanhExp",
    "TanhExponential",
    "atan",
    "tanh",
]
