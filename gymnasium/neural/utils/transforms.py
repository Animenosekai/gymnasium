from gymnasium import np
from gymnasium import typed as t


def image_to_column(
    input_data: t.Tensor,
    filter_h: int,
    filter_w: int,
    stride: int = 1,
    pad: int = 0,
):
    """
    Parameters
    ----------
    input_data: t.Tensor | t.Vector
    filter_h: int
    filter_w: int
    stride: int, default = 1
    pad: int, default = 0

    Raises
    ------
    ValueError
    """
    # Extract the shape from one's image
    N, C, H, W = input_data.shape
    # Make sure that the convolution can be executed
    # TODO: replace by a warning
    if (H + 2 * pad - filter_h) % stride == 0 or (W + 2 * pad - filter_w) % stride == 0:
        raise ValueError("Invalid parameters")
    # Initialize the output dimensions
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    # Pad the input data
    padding = ((0, 0), (0, 0), (pad, pad), (pad, pad))
    image = np.pad(input_data, padding)
    # Initialize the output
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))
    # For loops...
    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            col[:, :, y, x, :, :] = image[:, :, y:y_max:stride, x:x_max:stride]
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return col


def column_to_image(
    col: t.Tensor,
    input_shape: tuple,
    filter_h: int,
    filter_w: int,
    stride: int = 1,
    pad: int = 0,
):
    """
    Parameters
    ----------
    col: t.Tensor
    input_shape: tuple
    filter_h: int
    filter_w: int
    stride: int, default = 1
    pad: int, default = 0

    Raises
    ------
    ValueError
    """
    # Extract the shape from one's image
    N, C, H, W = input_shape
    # Make sure that the convolution can be executed
    # TODO: replace by a warning
    if (H + 2 * pad - filter_h) % stride == 0 or (W + 2 * pad - filter_w) % stride == 0:
        raise ValueError("Invalid parameters")
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(
        0,
        3,
        4,
        5,
        1,
        2,
    )
    image = np.zeros((N, C, H + 2 * pad + stride - 1, W + 2 * pad + stride - 1))
    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            image[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]
    return image[:, :, pad : H + pad, pad : W + pad]
