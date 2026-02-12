# gymnasium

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
  - `Rich`: Beautiful console progress bars and status updates.
  - `Tqdm`: Classic progress bars for long-running tasks.
  - `Matplotlib`: Real-time loss/accuracy plots.
  - `Server (FastAPI)`: Remote monitoring via a web API.
- **Built-in Metrics**: Accuracy, Precision, Recall, and more.
- **Persistence**: Save and load models using standard `.npz` and `.json` formats.
- **Datasets**: Easy-to-use loaders for datasets like MNIST.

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

### Using uv (Recommended)

```bash
# Core only
uv add gymnasium

# With specific features
uv add gymnasium[rich,tqdm,matplotlib,server,jax]

# With all optional dependencies
uv add gymnasium[all]
```

### Using pip

```bash
# Core only
pip install gymnasium

# With all reporters and JAX support
pip install "gymnasium[all]"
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

Look at `example.py` for a complete example of defining a simple feedforward network, loading the MNIST dataset, and training with a reporter.

### Training Loop

Gymnasium organizes training around a `Network` and `Dataset` abstraction. A typical workflow is:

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

Networks can be saved and loaded using the built-in persistence helpers. Models are stored as `.npz` and metadata in `.json`.

```python
network.save("my_model.npz")
loaded = Network.load("my_model.npz")
```

### Reporters

Reporters are pluggable and control how training progress is displayed. You can use a console reporter like `RichReporter`, a progress-bar reporter like `TqdmReporter`, or a remote reporter like `ServerReporter`.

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

# ... setup network ...

with ServerReporter(host="127.0.0.1", port=8000) as reporter:
    network.train(dataset=train_set, report=reporter)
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
