"""Testing the neural network on the MNIST dataset."""
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.neural.activations import ReLU, Sigmoid
from gymnasium.neural.layer import Layer
from gymnasium.neural.network import Network
from gymnasium.neural.reports.console import ConsoleReport
from gymnasium.neural.set import Set
from torchvision import transforms
from torchvision.datasets import MNIST

# Load the MNIST dataset
mnist_train = MNIST(
    "./mnist", train=True, download=True, transform=transforms.ToTensor()
)
mnist_test = MNIST(
    "./mnist", train=False, download=True, transform=transforms.ToTensor()
)
# Convert the training images and labels to numpy arrays
train_images = mnist_train.data.numpy().reshape(-1, 28 * 28) / 255.0
train_labels = mnist_train.targets.numpy()
# Convert the test images and labels to numpy arrays
test_images = mnist_test.data.numpy().reshape(-1, 28 * 28) / 255.0
test_labels = mnist_test.targets.numpy()


def one_hot_encode(labels, num_classes=10):
    """
    One hot encode a list of sample labels. Return a one-hot encoded vector for each label.
    : labels: List of sample Labels
    : return: Numpy array of one-hot encoded labels

    Parameters
    ----------
    labels
    num_classes: default = 10
    """
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot


# One-hot encode the labels
train_labels = one_hot_encode(train_labels)
test_labels = one_hot_encode(test_labels)
training_set = Set(train_images, train_labels)
test_set = Set(test_images, test_labels)
# Create a network with 2 layers
# (1): The number of elements in the output vector
# (2): The number of elements in the input vector
# (3): The activation function
#                   (1)         (2)            (3)                    (1) (2)   (3)
#                   vvv vvvvvvvvvvvvvvvvvvv  vvvvvvv                  vvv vvv vvvvvvv
print("Shape:", train_images.shape)
network = Network(
    [Layer.generate(32, train_images.shape[1], ReLU), Layer.generate(10, 32, Sigmoid)]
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
network.train(training_set, 1, batch_size=32, report=ConsoleReport())
print("Done training!")
print("Loss", network.loss(test_set))
print("Accuracy", network.accuracy(test_set))
# Display the first 10 images and labels from the test set
for i in range(50):
    # plt.subplot(2, 5, i + 1)
    output = network.forward(test_set.inputs[i])
    print("Output:", output)
    print("Expected:", test_set.expected[i])
    print("Prediction:", np.argmax(output))
    print("Expected:", np.argmax(test_set.expected[i]))
    plt.subplot(10, 25, i + 1)
    plt.imshow(test_set.inputs[i].reshape(28, 28), cmap="gray")
    # plt.title(np.argmax(test_set.expected[i]))
    plt.title(np.argmax(output))
    plt.axis("off")
# Show the plot
plt.show()

