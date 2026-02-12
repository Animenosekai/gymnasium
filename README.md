# gymnasium

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Animenosekai/gymnasium/actions/workflows/ci.yml/badge.svg)](https://github.com/Animenosekai/gymnasium/actions)

<img src="./assets/logo.png" alt="Logo" align="right" height="220px">

A simple, lightweight, and fully-typed machine learning framework built from scratch with NumPy (and JAX support).

***Neural networks made approachable.***

## Index

- [Index](#index)
- [Features](#features)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
    - [Using uv (Recommended)](#using-uv-recommended)
    - [Using pip](#using-pip)
  - [Development](#development)
- [Usage](#usage)
  - [Quickstart](#quickstart)
  - [Training Loop](#training-loop)
  - [Persistence](#persistence)
  - [Reporters](#reporters)
- [Advanced Features](#advanced-features)
  - [JAX Engine](#jax-engine)
  - [Remote Monitoring \& Control](#remote-monitoring--control)
- [References](#references)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Pure Python & NumPy**: Core logic is implemented in NumPy for clarity and ease of installation.
- **JAX Acceleration**: Optional JAX support for faster training on CPU, GPU, and TPU.
- **Fully Typed**: Extensively typed with PEP 484/585/673/675, compatible with `mypy` and `pyright`.
- **Modular Reporters**: Built-in support for multiple training reporters:
  - `ConsoleReport`: Basic console logging.
  - `RichReporter`: Beautiful console progress bars and status updates.
  - `TqdmReporter`: Classic progress bars for long-running tasks.
  - `MatplotlibReporter`: Real-time loss/accuracy plots.
  - `ServerReporter`: Remote monitoring via a web API (FastAPI).
  - `WebsiteReporter`: Web-based training dashboard.
- **Built-in Metrics**: Accuracy, Precision, Recall, and more.
- **Persistence**: Save and load models using compressed `.npz` files.
- **Dataset Loaders**: Easy-to-use loaders for datasets like MNIST.

## Getting Started

### Prerequisites

You will need Python 3.10 or newer to run this library.

```bash
# vermin output
Minimum required versions: 3.10
Incompatible versions:     2.x
```

> If you don't directly have Python 3.10+, `uv` will download and manage the correct version for you.

### Installation

#### Using uv (Recommended)

```bash
# Core only
uv add git+https://github.com/Animenosekai/gymnasium.git

# With specific features
uv add "git+https://github.com/Animenosekai/gymnasium.git[rich,tqdm,matplotlib,server,jax]"

# With all optional dependencies
uv add "git+https://github.com/Animenosekai/gymnasium.git[all]"
```

#### Using pip

```bash
# Core only
pip install git+https://github.com/Animenosekai/gymnasium.git

# With all reporters and JAX support
pip install "git+https://github.com/Animenosekai/gymnasium.git[all]"
```

### Development

For development, we recommend using [uv](https://docs.astral.sh/uv/) to manage the environment and dependency groups.

```bash
$ git clone https://github.com/Animenosekai/gymnasium
$ cd gymnasium

# Create virtual environment and install all dependencies (including dev)
$ uv sync

# Activate the environment
$ source .venv/bin/activate
```

> [!NOTE]
> Alternatively, you can use `uv run <command>` to run commands within the virtual environment without activating it.

## Usage

### Quickstart

```bash
python example.py
```

Look at [example.py](example.py) for a complete example of defining a simple feedforward network, loading the MNIST dataset, and training with a reporter.

```python
from gymnasium import Network, load_mnist
from gymnasium.neural.activations import ReLU, Softmax
from gymnasium.neural.layers import ActivationLayer, Dropout, Linear
from gymnasium.neural.losses import CrossEntropyLoss
from gymnasium.neural.optimizers import Adam
from gymnasium.neural.reports import TqdmReporter

# Load MNIST dataset
train_set, test_set = load_mnist("assets/mnist")

# Build network
network = Network(
    layers=[
        Linear(784, 128),
        ActivationLayer(ReLU()),
        Dropout(0.2),
        Linear(128, 10),
        ActivationLayer(Softmax()),
    ],
    loss_func=CrossEntropyLoss(),
    optimizer=Adam(learning_rate=0.001),
)

# Train the network
reporter = TqdmReporter()
network.train(
    training_set=train_set,
    validation_set=test_set,
    epochs=10,
    batch_size=32,
    report=reporter,
)
```

### Training Loop

Gymnasium organizes training around a `Network` and `Set` abstraction. A typical workflow is:

1. Build a network from layers.
2. Load or create a dataset.
3. Train with a reporter.

You can browse the concrete implementations in the neural package:

- Layers: `gymnasium/neural/layers`
- Networks: `gymnasium/neural/networks`
- Losses: `gymnasium/neural/losses`
- Optimizers: `gymnasium/neural/optimizers`
- Datasets: `gymnasium/neural/sets`

### Persistence

Networks can be saved and loaded using the built-in persistence helpers. Models are stored as compressed `.npz` files with metadata.

```python
# Save model
network.dump("my_model.npz")

# Load model
loaded = Network.load("my_model.npz")
```

### Reporters

Reporters are pluggable and control how training progress is displayed. You can use a basic console reporter like `ConsoleReport`, a rich console reporter like `RichReporter`, a progress-bar reporter like `TqdmReporter`, a plotting reporter like `MatplotlibReporter`, or a remote reporter like `ServerReporter` or `WebsiteReporter`.

## Advanced Features

### JAX Engine

If `jax` and `jaxlib` are installed, Gymnasium will automatically use JAX for array operations (via `gymnasium.np`). You can force the backend by setting the `GYMNASIUM_BACKEND` environment variable.

Accepted values are `auto` (default), `numpy`, and `jax`.

```bash
# Force NumPy backend
GYMNASIUM_BACKEND=numpy python example.py

# Force JAX backend (requires jax + jaxlib)
GYMNASIUM_BACKEND=jax python example.py
```

### Remote Monitoring & Control

Start a web server to monitor and control your training from anywhere:

```python
from gymnasium.neural.reports import ServerReporter

# ... setup network and datasets ...

with ServerReporter(host="127.0.0.1", port=8000) as reporter:
    network.train(
        training_set=train_set,
        validation_set=test_set,
        epochs=10,
        batch_size=32,
        report=reporter,
    )
```

Then visit `http://127.0.0.1:8000/state` for status, or use the interactive endpoints:

- `POST /pause`: Pause training.
- `POST /resume`: Resume training.
- `POST /stop`: Stop training comfortably.
- `POST /save?path=my_model.npz`: Save the model mid-training.
- `POST /hyper/learning_rate?value=0.01`: Change learning rate on the fly.
- `WS /ws`: Stream real-time updates via WebSockets.

## References

- <https://pjreddie.com/media/files/papers/yolo.pdf>
- <https://arxiv.org/pdf/1506.01497.pdf>
- <https://arxiv.org/abs/1409.4842>
- <https://lilianweng.github.io/posts/2017-10-29-object-recognition-part-1/>
- <https://medium.com/analytics-vidhya/create-custom-object-detection-without-using-tensorflow-api-230159a58207>
- <https://www.quora.com/How-would-you-train-a-convolutional-neural-network-from-scratch-without-pre-training-like-with-TensorFlow-or-Keras-in-Pytorch>
- <https://www.youtube.com/watch?v=FuYPltuc7Jk&list=PL6Yc5OUgcoTn3JYaFcfYZyrQOsHKXYP5z>
- <https://www.kaggle.com/code/wwsalmon/simple-mnist-nn-from-scratch-numpy-no-tf-keras/notebook>
- <https://stats.stackexchange.com/questions/241888/what-are-neurons-in-neural-networks-how-do-they-work>
- <https://www.youtube.com/watch?v=0QczhVg5HaI>
- <https://srnghn.medium.com/deep-learning-overview-of-neurons-and-activation-functions-1d98286cf1e4>
- <https://towardsdatascience.com/activation-functions-neural-networks-1cbd9f8d91d6>
- <https://towardsdatascience.com/understanding-input-and-output-shapes-in-convolution-network-keras-f143923d56ca>
- <https://paperswithcode.com/methods/category/activation-functions>
- <http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf>
- <https://www.asimovinstitute.org/author/fjodorvanveen/>
- <https://towardsdatascience.com/math-neural-network-from-scratch-in-python-d6da9f29ce65>
- <https://github.com/omaraflak/Medium-Python-Neural-Network/tree/master>
- <https://praedictia.com/page/la-reconnaissance-dimages/lhistoire-de-la-reconnaissance-dimages.html>
- <https://arxiv.org/pdf/1412.6980.pdf>

## Testing

Run the full test suite with `pytest`:

```bash
pytest
```

With coverage:

```bash
pytest --cov=gymnasium --cov-report=term-missing
```

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please make sure to update or add tests as appropriate.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
