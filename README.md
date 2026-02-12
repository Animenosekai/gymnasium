# gymnasium

A simple, lightweight, and fully-typed machine learning framework built from scratch with NumPy (and JAX support).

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

## Installation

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

## Quick Start

```python
from gymnasium import Network, load_mnist
from gymnasium.neural.layers import Linear, ActivationLayer, Dropout
from gymnasium.neural.activations import ReLU, Softmax
from gymnasium.neural.optimizers import Adam
from gymnasium.neural.losses import CategoricalCrossEntropy
from gymnasium.neural.reports import TqdmReporter

# Load data
train_set, test_set = load_mnist("mnist/")

# Define network
network = Network(
    layers=[
        Linear(784, 128),
        ActivationLayer(ReLU()),
        Dropout(0.2),
        Linear(128, 10),
        ActivationLayer(Softmax())
    ],
    loss=CategoricalCrossEntropy(),
    optimizer=Adam(learning_rate=0.001)
)

# Train with a reporter
with TqdmReporter() as reporter:
    network.train(
        dataset=train_set,
        epochs=10,
        batch_size=32,
        report=reporter
    )

# Save model
network.dump("my_model.npz")
```

## Advanced Features

### JAX Engine
If `jax` and `jaxlib` are installed, Gymnasium will automatically use JAX for array operations (via `gymnasium.np`). You can force the backend by setting the `GYMNASIUM_BACKEND` environment variable.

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
