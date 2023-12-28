from gymnasium.neural.activations import Sigmoid
from gymnasium.neural.layer import Layer
from gymnasium.neural.network import Network
from torchvision.datasets.mnist import MNIST

# Load the MNIST dataset
mnist = MNIST("./mnist", download=True)
# Flattening each image into a single vector
train_data = mnist.train_data.reshape(
    (mnist.train_data.shape[0], mnist.train_data.shape[1] * mnist.train_data.shape[2])
)
# Create a network with 1 layer
# network = Network([Layer.generate(train_data.shape[0], train_data.shape[1], Sigmoid)])
network = Network([Layer.generate(32, train_data.shape[1], Sigmoid)])
# Train the network
network.train(train_data.numpy(), mnist.train_labels.numpy(), 20)
print("Done training!")
print("Loss", network.loss(train_data.numpy(), mnist.train_labels.numpy()))
print("Accuracy", network.accuracy(train_data.numpy(), mnist.train_labels.numpy()))

