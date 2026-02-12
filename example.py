"""Example usage of gymnasium to train a simple feedforward neural network on the MNIST dataset."""

from gymnasium import Network, load_mnist
from gymnasium.neural.activations import ReLU, Softmax
from gymnasium.neural.layers import ActivationLayer, Dropout, Linear
from gymnasium.neural.losses import CrossEntropyLoss
from gymnasium.neural.optimizers import Adam
from gymnasium.neural.reports import TqdmReporter

# Load data
train_set, test_set = load_mnist("assets/mnist")

# Define network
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

# Train with a reporter
reporter = TqdmReporter()
network.train(
    training_set=train_set,
    validation_set=test_set,
    epochs=10,
    batch_size=32,
    report=reporter,
)

# Save model
network.dump("my_model.npz")

network = Network.load("my_model.npz")
