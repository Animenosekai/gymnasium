"""Testing the neural network on the MNIST dataset."""
from gymnasium.neural.activations import Sigmoid
from gymnasium.neural.layer import Layer
from gymnasium.neural.network import Network
from torchvision.datasets.mnist import MNIST

# Load the MNIST dataset
mnist = MNIST("./mnist", download=True)
# Flattening each image into a single vector
train_data = mnist.train_data.reshape(
    (mnist.train_data.shape[0], mnist.train_data.shape[1] * mnist.train_data.shape[2])
).numpy()
train_labels = mnist.train_labels.numpy()
# Create a network with 2 layers
# (1): The number of elements in the output vector
# (2): The number of elements in the input vector
# (3): The activation function
#                   (1)         (2)            (3)                    (1) (2)   (3)
#                   vvv vvvvvvvvvvvvvvvvvvv  vvvvvvv                  vvv vvv vvvvvvv
network = Network(
    [Layer.generate(32, train_data.shape[1], Sigmoid), Layer.generate(10, 32, Sigmoid)]
)
# Input (train_data.shape[0] elements with each one being a vector of train_data.shape[1] elements)
#     |
#     v
# Layer (32 neurons with each one having train_data.shape[1] inputs)
#     |
#     v
# Layer (10 neurons with each one having 32 inputs)
#     |
#     v
# Output (10 elements)
# Train the network
network.train(train_data, train_labels, 10)
print("Done training!")
print("Loss", network.loss(train_data, train_labels))
print("Accuracy", network.accuracy(train_data, train_labels))

