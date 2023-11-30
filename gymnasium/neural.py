"""
The neural network architecture.

What is a neural network?
-------------------------
A neural network is a machine learning model that is inspired by the human
brain. It consists of layers of neurons. Each neuron takes in some inputs,
performs a computation, and outputs a value. The output of one neuron is
passed as input to the next layer of neurons. The output of the last layer
is the output of the network.

What is a neuron?
-----------------
A neuron is a computational unit that takes in some inputs, performs a
computation, and outputs a value. The inputs to a neuron are multiplied by
weights, summed together, and passed through an activation function. The
output of the activation function is the output of the neuron.

What is an activation function?
-------------------------------
An activation function is a function that takes in a value and outputs a
value. The activation function is applied to the sum of the weighted inputs
to the neuron. The activation function is generally a sigmoid function.

What is a sigmoid function?
---------------------------
A sigmoid function is a function that takes in a value and outputs a value.
The sigmoid function is defined as:

    sigmoid(z) = 1 / (1 + exp(-z))

What is a ReLU function?
------------------------
A ReLU function is a function that takes in a value and outputs a value. The
ReLU function is defined as:

    relu(z) = max(0, z)

What is a softmax function?
---------------------------
A softmax function is a function that takes in a vector of values and outputs
a vector of values. The softmax function is defined as:

    softmax(a) = exp(a) / sum(exp(a))

What is a layer?
----------------
A layer is a collection of neurons. The inputs to a layer are passed as
inputs to each neuron in the layer. The outputs of the neurons in the layer
are the outputs of the layer.

What is a network?
------------------
A network is a collection of layers. The inputs to the network are passed as
inputs to the first layer. The outputs of the last layer are the outputs of
the network.

What is backpropagation?
------------------------
Backpropagation is an algorithm for computing the gradients of the loss with
respect to the parameters of the network. The gradients of the loss with
respect to the parameters are used to update the parameters of the network
using gradient descent.

What is gradient descent?
-------------------------
Gradient descent is an algorithm for updating the parameters of the network
using the gradients of the loss with respect to the parameters of the network.
The parameters are updated by subtracting the gradients of the loss with
respect to the parameters of the network multiplied by the learning rate from
the parameters of the network.

What is a loss function?
------------------------
A loss function is a function that takes in the output of the network and the
expected output of the network and outputs a value. The loss function is used
to measure the performance of the network.

What is a cost function?
------------------------
A cost function is a function that takes in the output of the network and the
expected output of the network and outputs a value. The cost function is used
to measure the performance of the network.

What is a metric?
-----------------
A metric is a function that takes in the output of the network and the
expected output of the network and outputs a value. The metric is used to
measure the performance of the network.

What is a hyperparameter?
-------------------------
A hyperparameter is a parameter that is set before training the network.
Examples of hyperparameters are the number of layers in the network, the
number of neurons in each layer, the learning rate, and the number of epochs.

What is a parameter?
--------------------
A parameter is a parameter that is learned during training. Examples of
parameters are the weights and biases of the network.

What is a weight?
-----------------
A weight is a parameter that is learned during training. The weights are
multiplied by the inputs to the neuron.

What is a bias?
---------------
A bias is a parameter that is learned during training. The bias is added to
the weighted inputs to the neuron.

What is a learning rate?
------------------------
A learning rate is a hyperparameter that is set before training the network.
The learning rate is used to update the parameters of the network using
gradient descent.

What is an epoch?
-----------------
An epoch is a hyperparameter that is set before training the network. The
number of epochs is the number of times the network is trained on the entire
training set.

What is a mini-batch?
---------------------
A mini-batch is a hyperparameter that is set before training the network.
The size of the mini-batches is the number of examples in each mini-batch.

Why do we use mini-batches?
---------------------------
We use mini-batches because it is faster to compute the gradients of the loss
with respect to the parameters of the network using mini-batches than it is
to compute the gradients of the loss with respect to the parameters of the
network using the entire training set.

What is a training set?
-----------------------
A training set is a set of examples that is used to train the network.

What is a validation set?
-------------------------
A validation set is a set of examples that is used to validate the network
during training.

What is a test set?
-------------------
A test set is a set of examples that is used to test the network after
training.
"""
import dataclasses
import pathlib
import pickle
import typing

import numpy as np


def sigmoid(z: float) -> float:
    """
    Compute the sigmoid function.

    Parameters
    ----------
    z: float
        The input to the sigmoid function.

    Returns
    -------
    float
        The output of the sigmoid function.
    """
    return 1 / (1 + np.exp(-z))


def relu(z: float) -> float:
    """
    Compute the ReLU function.

    Parameters
    ----------
    z: float
        The input to the ReLU function.

    Returns
    -------
    float
        The output of the ReLU function.
    """
    return np.maximum(z, 0)


def relu_prime(z: float) -> float:
    """
    Compute the derivative of the ReLU function.

    Parameters
    ----------
    z: float
        The input to the ReLU function.

    Returns
    -------
    float
        The derivative of the ReLU function.
    """
    return z > 0


def softmax(a: np.ndarray) -> np.ndarray:
    """
    Compute the softmax function.

    Parameters
    ----------
    a: np.ndarray
        The input to the softmax function.

    Returns
    -------
    np.ndarray
        The output of the softmax function.
    """
    exps = np.exp(a - np.max(a))
    return exps / np.sum(exps)


@dataclasses.dataclass
class Neuron:
    """A neuron in a neural network"""

    weights: np.ndarray
    "The weights of the neuron."
    bias: float
    "The bias of the neuron."
    activation: typing.Callable[[float], float] = sigmoid
    "The activation function of the neuron. This is generally a sigmoid function."

    def forward(self, inputs: np.ndarray) -> float:
        """
        Compute the output of the neuron.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the neuron.

        Returns
        -------
        float
            The output of the neuron.
        """
        return self.activation(np.dot(inputs, self.weights) + self.bias)

    def update(self, inputs: np.ndarray, error: float, learning_rate: float):
        """
        Update the weights and bias of the neuron.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the neuron.
        error: float
            The error of the neuron.
        learning_rate: float
            The learning rate of the neuron.
        """
        self.weights += learning_rate * error * inputs
        self.bias += learning_rate * error

    @staticmethod
    def generate(
        num_inputs: int, activation: typing.Callable[[float], float] = sigmoid
    ) -> "Neuron":
        """
        Generate a neuron.

        Parameters
        ----------
        num_inputs: int
            The number of inputs to the neuron.
        activation: (None) -> float | (float) -> float | typing.Callable[[np.ndarray], float]
            The activation function of the neuron.

        Returns
        -------
        Neuron
            The neuron.
        """
        return Neuron(np.random.randn(num_inputs), np.random.randn(), activation)


@dataclasses.dataclass
class Layer:
    """A layer of neurons in a neural network"""

    neurons: typing.List[Neuron]
    "The neurons in the layer."

    def forward(self, inputs: np.ndarray):
        """
        Compute the output of the layer.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the layer.

        Returns
        -------
        np.ndarray
            The output of the layer.
        """
        return np.array([neuron.forward(inputs) for neuron in self.neurons])

    @staticmethod
    def generate(
        num_neurons: int,
        num_inputs: int,
        activation: typing.Callable[[float], float] = sigmoid,
    ):
        """
        Generate a layer of neurons.

        Parameters
        ----------
        num_neurons: int
            The number of neurons in the layer.
        num_inputs: int
            The number of inputs to each neuron.
        activation: (None) -> float | (float) -> float | typing.Callable[[np.ndarray], float]
            The activation function of the neurons.

        Returns
        -------
        Layer
            The layer of neurons.
        """
        return Layer(
            [Neuron.generate(num_inputs, activation) for _ in range(num_neurons)]
        )

    def update(self, inputs: np.ndarray, errors: np.ndarray, learning_rate: float):
        """
        Update the weights and biases of the layer.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the layer.
        errors: np.ndarray
            The errors of the layer.
        learning_rate: float
            The learning rate of the layer.
        """
        for neuron, error in zip(self.neurons, errors):
            neuron.update(inputs, error, learning_rate)

    @property
    def weights(self):
        """
        Get the weights of the layer.

        Returns
        -------
        np.ndarray
            The weights of the layer.
        """
        return np.array([neuron.weights for neuron in self.neurons])

    @property
    def biases(self):
        """
        Get the biases of the layer.

        Returns
        -------
        np.ndarray
            The biases of the layer.
        """
        return np.array([neuron.bias for neuron in self.neurons])

    @weights.setter
    def weights(self, weights):
        """
        Set the weights of the layer.

        Parameters
        ----------
        weights: np.ndarray
            The weights of the layer.
        """
        for neuron, weights in zip(self.neurons, weights):
            neuron.weights = weights

    @biases.setter
    def biases(self, biases):
        """
        Set the biases of the layer.

        Parameters
        ----------
        biases: np.ndarray
            The biases of the layer.
        """
        for neuron, bias in zip(self.neurons, biases):
            neuron.bias = bias


class Network:
    """A simple neural network"""

    def __init__(self, layers: typing.List[Layer]):
        """
        Initialize the network.

        Parameters
        ----------
        layers: list
        sizes: list
            A list of integers specifying the number of neurons in each layer.
            The first integer is the number of neurons in the input layer.
            The last integer is the number of neurons in the output layer.
            The integers in between are the number of neurons in the hidden
            layers.
        """
        self.layers = layers

    def forward(self, input: np.ndarray):
        """
        Compute the output of the network.

        Parameters
        ----------
        input: np.ndarray
            The input to the network, an array of shape (n, m) where n is the
            number of inputs and m is the number of examples.

        Returns
        -------
        np.ndarray
            The output of the network, an array of shape (k, m) where k is the
            number of outputs and m is the number of examples.
        """
        for layer in self.layers:
            input = layer.forward(input)
        return softmax(input)

    def train(
        self,
        inputs: np.ndarray,
        expected: np.ndarray,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        inputs_validation: np.ndarray,
        expected_validation: np.ndarray,
    ):
        """
        Train the network.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.
        epochs: int
            The number of epochs to train for.
        batch_size: int
            The size of the mini-batches.
        learning_rate: float
            The learning rate.
        inputs_validation: np.ndarray
            The validation data, an array of shape (n, m) where n is the
            number of inputs and m is the number of examples.
        expected_validation: np.ndarray
            The validation labels, an array of shape (k, m) where k is the
            number of outputs and m is the number of examples.
        """
        m = inputs.shape[1]
        m_validation = inputs_validation.shape[1]
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            # shuffle training data
            permutation = np.random.permutation(m)
            inputs = inputs[:, permutation]
            expected = expected[:, permutation]
            # split training data into mini-batches
            for k in range(0, m, batch_size):
                inputs_batch = inputs[:, k : k + batch_size]
                expected_batch = expected[:, k : k + batch_size]
                # compute gradients
                weights_diff, bias_diff = self.backprop(inputs_batch, expected_batch)
                # update parameters
                # self.weights = [w - learning_rate * dw for w, dw in zip(self.weights, weights_diff)]
                # self.biases = [b - learning_rate * db for b, db in zip(self.biases, bias_diff)]
                for layer, dw, db in zip(self.layers, weights_diff, bias_diff):
                    layer.update(inputs_batch, dw, learning_rate)
            # compute training and validation loss
            loss = self.loss(inputs, expected)
            loss_validation = self.loss(inputs_validation, expected_validation)
            print(f"Loss: {loss:.4f}, Loss validation: {loss_validation:.4f}")

    def backprop(self, inputs: np.ndarray, expected: np.ndarray) -> typing.Tuple[list, list]:
        """
        Compute the gradients.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.

        Returns
        -------
        list
            The gradients of the weights.
            The gradients of the biases.
        """
        m = inputs.shape[1]
        # forward propagation
        outputs = [inputs]
        for layer in self.layers:
            outputs.append(layer.forward(outputs[-1]))
        # backward propagation
        weights_diff = []
        bias_diff = []
        outputs_diff = outputs[-1] - expected
        for layer, a in zip(reversed(self.layers), reversed(A[:-1])):
            weights_diff.append(np.dot(outputs_diff, a.T) / m)
            bias_diff.append(np.mean(outputs_diff, axis=1, keepdims=True))
            outputs_diff = np.dot(layer.weights.T, outputs_diff) * relu_prime(a)
        return (weights_diff[::-1], bias_diff[::-1])

    # def backprop(self, inputs: np.ndarray, expected):
    #     """
    #     Compute the gradients of the loss with respect to the parameters.
    #     Parameters
    #     ----------
    #     inputs: np.ndarray
    #         The training data, an array of shape (n, m) where n is the number
    #         of inputs and m is the number of examples.
    #     expected: np.ndarray
    #         The training labels, an array of shape (k, m) where k is the number
    #         of outputs and m is the number of examples.
    #     Returns
    #     -------
    #     weights_diff: list
    #         A list of the gradients of the loss with respect to the weights.
    #     bias_diff: list
    #         A list of the gradients of the loss with respect to the biases.
    #     """
    #     m = inputs.shape[1]
    #     # forward prop
    #     A = [inputs]
    #     Z = []
    #     for b, w in zip(self.biases, self.weights):
    #         z = np.dot(w, A[-1]) + b
    #         Z.append(z)
    #         a = relu(z)
    #         A.append(a)
    #     # backward prop
    #     weights_diff = []
    #     bias_diff = []
    #     outputs_diff = A[-1] - expected
    #     for a, z, w in zip(A[-2::-1], Z[::-1], self.weights[::-1]):
    #         dw = np.dot(outputs_diff, a.T) / m
    #         db = np.sum(outputs_diff, axis=1, keepdims=True) / m
    #         weights_diff.append(dw)
    #         bias_diff.append(db)
    #         outputs_diff = np.dot(w.T, outputs_diff) * relu_prime(z)
    #     weights_diff.reverse()
    #     bias_diff.reverse()
    #     return (weights_diff, bias_diff)

    def loss(self, inputs: np.ndarray, expected: np.ndarray) -> float:
        """
        Compute the loss.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.

        Returns
        -------
        float
            The loss.
        """
        m = inputs.shape[1]
        A = self.forward(inputs)
        return -np.sum(expected * np.log(A)) / m

    def accuracy(self, inputs: np.ndarray, expected: np.ndarray) -> float:
        """
        Compute the accuracy.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.

        Returns
        -------
        float
            The accuracy.
        """
        A = self.forward(inputs)
        return np.mean(np.argmax(A, axis=0) == np.argmax(expected, axis=0))

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """
        Predict the labels for the data.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.

        Returns
        -------
        np.ndarray
            The predicted labels, an array of shape (k, m) where k is the
            number of outputs and m is the number of examples.
        """
        A = self.forward(inputs)
        return np.argmax(A, axis=0)

    def save(self, filename: str | pathlib.Path):
        """
        Save the network to a file.

        Parameters
        ----------
        filename: Path | str
            The name of the file to save the network to.
        """
        with open(filename, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename: str | pathlib.Path) -> "Network":
        """
        Load the network from a file.

        Parameters
        ----------
        filename: Path | str
            The name of the file to load the network from.

        Returns
        -------
        Network
            The network loaded from the file.
        """
        with open(filename, "rb") as f:
            return pickle.load(f)

