"""Testing the neural network on the MNIST dataset."""
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.neural.activations import Sigmoid
from gymnasium.neural.layer import Layer
from gymnasium.neural.network import Network
from gymnasium.neural.set import Set
from gymnasium.neural.reports.console import ConsoleReport

# We are training the network on a random polynomial
DEGREE = 5
SAMPLES = 10000
EPOCHS = 10
POLYNOMIAL = np.polynomial.Polynomial(np.random.random_sample(DEGREE))
train_data = np.array([[i * SAMPLES] for i in np.random.random_sample(SAMPLES)])
print(train_data)
train_set, test_set = Set(
    train_data,
    np.array([POLYNOMIAL(i[0]) for i in train_data])
).partition(0.9, 0.1)
# Create a network with 2 layers
# (1): The number of elements in the output vector
# (2): The number of elements in the input vector
# (3): The activation function
#                   (1)         (2)            (3)                    (1) (2)   (3)
#                   vvv vvvvvvvvvvvvvvvvvvv  vvvvvvv                  vvv vvv vvvvvvv
# [Layer.generate(32, train_data.shape[1], Sigmoid), Layer.generate(1, 32, Sigmoid)]
# network = Network([Layer.generate(1, train_data.shape[1], Sigmoid)])
network = Network(
    [Layer.generate(32, train_data.shape[1], Sigmoid), Layer.generate(1, 32, Sigmoid)]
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
network.train(train_set, EPOCHS, report=ConsoleReport())
print("Done training!")
print("Loss", network.loss(test_set))
print("Accuracy", network.accuracy(test_set))
plt.plot(test_set.inputs, test_set.expected, "ro")
plt.plot(test_set.inputs, network.forward(test_set.inputs), "bo")
# Styling the plot
plt.title("Polynomial Regression")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(["Actual", "Predicted"])
# Show the plot
plt.show()

