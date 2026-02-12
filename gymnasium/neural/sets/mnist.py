"""MNIST dataset loader"""

import struct
from pathlib import Path

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.set import Set


def load_idx(path: Path) -> t.Tensor:
    """
    Load data from an IDX file.

    Parameters
    ----------
    path: Path
        The path to the IDX file.

    Returns
    -------
    t.Tensor
        The data as a NumPy array.

    """
    with path.open("rb") as f:
        # Read magic number and dimensions
        magic, size = struct.unpack(">II", f.read(8))
        if magic == 2051:  # Images
            rows, cols = struct.unpack(">II", f.read(8))
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(size, rows * cols)
        elif magic == 2049:  # Labels
            data = np.frombuffer(f.read(), dtype=np.uint8)
        else:
            msg = f"Invalid magic number {magic} in {path}"
            raise ValueError(msg)

        return data.astype(np.float64)


def to_one_hot(labels: t.Tensor, num_classes: int = 10) -> t.Tensor:
    """
    Convert labels to one-hot encoding.

    Parameters
    ----------
    labels: t.Tensor
        The labels to convert.
    num_classes: int, default = 10
        The number of classes.

    Returns
    -------
    t.Tensor
        The one-hot encoded labels.

    """
    one_hot = np.zeros((labels.shape[0], num_classes))
    for i, label in enumerate(labels):
        one_hot[i, int(label)] = 1.0
    return one_hot


def load_mnist(
    path: str | Path,
    *,
    one_hot: bool = True,
    normalize: bool = True,
) -> tuple[Set, Set]:
    """
    Load the MNIST dataset.

    Parameters
    ----------
    path: str | Path
        The path to the root directory containing 'MNIST/raw/'.
    one_hot: bool, default = True
        Whether to return the labels in one-hot encoding.
    normalize: bool, default = True
        Whether to normalize the images to [0, 1].

    Returns
    -------
    tuple[Set, Set]
        The training and testing sets.

    """
    root = Path(path)
    # Check if we are inside the 'MNIST/raw' or just the parent
    raw_path = root / "MNIST" / "raw"
    if not raw_path.exists():
        raw_path = root / "raw"
    if not raw_path.exists():
        raw_path = root

    files = {
        "train_img": "train-images-idx3-ubyte",
        "train_lbl": "train-labels-idx1-ubyte",
        "test_img": "t10k-images-idx3-ubyte",
        "test_lbl": "t10k-labels-idx1-ubyte",
    }

    data = {}
    for key, filename in files.items():
        file_path = raw_path / filename
        if not file_path.exists():
            msg = f"MNIST file not found: {file_path}"
            raise FileNotFoundError(msg)
        data[key] = load_idx(file_path)

    if normalize:
        data["train_img"] /= 255.0
        data["test_img"] /= 255.0

    if one_hot:
        data["train_lbl"] = to_one_hot(data["train_lbl"])
        data["test_lbl"] = to_one_hot(data["test_lbl"])

    train_set = Set(inputs=data["train_img"], expected=data["train_lbl"])
    test_set = Set(inputs=data["test_img"], expected=data["test_lbl"])

    return train_set, test_set
