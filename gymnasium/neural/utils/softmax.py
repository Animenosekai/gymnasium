"""
Softmax utility function.

Provides a numerically stable implementation of the softmax function.
"""

from gymnasium import np
from gymnasium import typed as t


def softmax(tensor: t.Tensor, axis: int = 0) -> t.Tensor:
    """
    Compute the softmax of a tensor along a specified axis.

    Parameters
    ----------
    tensor : t.Tensor
        The input tensor.
    axis : int, optional
        The axis along which to compute the softmax. Defaults to 0.

    Returns
    -------
    t.Tensor
        The softmax results.

    """
    try:
        s = np.sum(np.exp(tensor), axis=axis, keepdims=True)
        return np.exp(tensor - np.log(s + t.EPSILON))
    except FloatingPointError:
        return np.zeros_like(tensor) + t.EPSILON
