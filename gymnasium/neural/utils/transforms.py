"""
Transformation utility functions for convolutional layers.

Provides image-to-column and column-to-image transformations to efficiently
perform convolutions using matrix multiplication.
"""

from gymnasium import np
from gymnasium import typed as t


def image_to_column(
    input_data: t.Tensor,
    filter_h: int,
    filter_w: int,
    stride: int = 1,
    pad: int = 0,
) -> t.Tensor:
    """
    Transform image data to a column matrix.

    Parameters
    ----------
    input_data : t.Tensor
        The input image data (N, C, H, W).
    filter_h : int
        The height of the filter/kernel.
    filter_w : int
        The width of the filter/kernel.
    stride : int, optional
        The stride of the convolution. Defaults to 1.
    pad : int, optional
        The padding applied to the image. Defaults to 0.

    Returns
    -------
    t.Tensor
        The column representation of the image data.

    Raises
    ------
    ValueError
        If the convolution parameters are invalid.

    """
    # Extract the shape from one's image
    n, c, h, w = input_data.shape
    # Make sure that the convolution can be executed
    if (h + 2 * pad - filter_h) % stride != 0 or (w + 2 * pad - filter_w) % stride != 0:
        msg = "Invalid parameters"
        raise ValueError(msg)
    # Initialize the output dimensions
    out_h = (h + 2 * pad - filter_h) // stride + 1
    out_w = (w + 2 * pad - filter_w) // stride + 1
    # Pad the input data
    padding = ((0, 0), (0, 0), (pad, pad), (pad, pad))
    image = np.pad(input_data, padding)
    # Initialize the output
    col = np.zeros((n, c, filter_h, filter_w, out_h, out_w))
    # For loops...
    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            col[:, :, y, x, :, :] = image[:, :, y:y_max:stride, x:x_max:stride]
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(n * out_h * out_w, -1)


def column_to_image(
    col: t.Tensor,
    input_shape: tuple,
    filter_h: int,
    filter_w: int,
    stride: int = 1,
    pad: int = 0,
) -> t.Tensor:
    """
    Transform a column matrix back to image data.

    Parameters
    ----------
    col : t.Tensor
        The column matrix.
    input_shape : tuple
        The expected shape of the target image data (N, C, H, W).
    filter_h : int
        The height of the filter/kernel.
    filter_w : int
        The width of the filter/kernel.
    stride : int, optional
        The stride of the convolution. Defaults to 1.
    pad : int, optional
        The padding applied to the image. Defaults to 0.

    Returns
    -------
    t.Tensor
        The image data representation.

    Raises
    ------
    ValueError
        If the convolution parameters are invalid.

    """
    # Extract the shape from one's image
    n, c, h, w = input_shape
    # Make sure that the convolution can be executed
    if (h + 2 * pad - filter_h) % stride != 0 or (w + 2 * pad - filter_w) % stride != 0:
        msg = "Invalid parameters"
        raise ValueError(msg)
    out_h = (h + 2 * pad - filter_h) // stride + 1
    out_w = (w + 2 * pad - filter_w) // stride + 1
    col = col.reshape(n, out_h, out_w, c, filter_h, filter_w).transpose(
        0,
        3,
        4,
        5,
        1,
        2,
    )
    image = np.zeros((n, c, h + 2 * pad + stride - 1, w + 2 * pad + stride - 1))
    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            image[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]
    return image[:, :, pad : h + pad, pad : w + pad]
