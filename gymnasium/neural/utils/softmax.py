from gymnasium import np
from gymnasium import typed as t


def softmax(tensor: t.Tensor, axis: int = 0):
    """
    Compute the softmax of a tensor along a specified axis.

    Parameters
    ----------
    tensor: t.Tensor
    axis: int, default = 0
    """
    try:
        s = np.sum(np.exp(tensor), axis=axis, keepdims=True)
        return np.exp(tensor - np.log(s + t.EPSILON))
    except FloatingPointError:
        return np.zeros_like(tensor) + t.EPSILON

