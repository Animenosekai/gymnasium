"""
What is a layer?
================
A layer is a collection of neurons. The inputs to a layer are passed as
inputs to each neuron in the layer. The outputs of the neurons in the layer
are the outputs of the layer.
"""
import dataclasses
import typing

import numpy as np
from gymnasium.neural.activations import ActivationFunction, Sigmoid
from gymnasium.neural.neuron import Neuron


@dataclasses.dataclass
<<<<<<< HEAD
Layer:
=======
class Layer:
>>>>>>> main
    """A layer of neurons in a neural network"""

    neurons: typing.List[Neuron]
    "The neurons in the layer."

    def forward(self, inputs: np.ndarray):
        """
        Compute the output of the layer.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the layer. Each input is a vector of different features.

        Returns
        -------
        np.ndarray
            The output of the layer.
        """
        # Compute the output of each neuron
        # This returns what the current neurons think the output should be
        if inputs.ndim >= 2:
            return np.array([[neuron.forward(input) for neuron in self.neurons] for input in inputs])
        # `inputs` is only a single element
        return np.array([neuron.forward(inputs) for neuron in self.neurons])

    # This allows us to call the layer like a function.
    # Example
    # -------
    # layer = Layer(...)
    # outputs = layer(inputs)
    __call__ = forward

    def update(self, weight_errors: np.ndarray, bias_errors: np.ndarray, learning_rate: float):
        """
        Update the weights and biases of the layer.
        Also called backpropagation.

        Parameters
        ----------
        weight_errors: np.ndarray[np.ndarray]
            The errors for the weights.
        bias_errors: np.ndarray
            The errors of the layer.
        learning_rate: float
            The learning rate of the layer.
        """
        # Update each neuron with its error
        for neuron, weight_error, bias_error in zip(self.neurons, weight_errors, bias_errors):
            neuron.update(weight_error, bias_error, learning_rate)

    def error(self, diff: np.ndarray, last_weights: np.ndarray, output: np.ndarray):
        """Compute the error for the previous layer"""
        # output2_diff == np.dot(output3 - expected, layer3.weights.T) * relu_prime(output2)
        # return np.dot(diff, last_weights.T) * [neuron.activation.derivative(output) for neuron in self.neurons]
        # return np.dot(diff, last_weights.T) * self.neurons[0].activation.derivative(output)
<<<<<<< HEAD
        # print("shape", output.shape)
        # print("derivative", self.neurons[0].activation.derivative(output).shape)

        return np.matmul(diff, last_weights.T) * self.neurons[0].activation.derivative(output)
        # return np.dot(diff, last_weights.T) * self.neurons[0].activation.derivative(output)
=======
        print("shape", output.shape)
        print("derivative", self.neurons[0].activation.derivative(output).shape)
        return np.dot(diff, last_weights.T) * self.neurons[0].activation.derivative(output)
>>>>>>> main

    @staticmethod
    def generate(
        num_neurons: int, num_inputs: int, activation: ActivationFunction = Sigmoid
    ):
        """
        Generate a layer of neurons.

        Parameters
        ----------
        num_neurons: int
            The number of neurons in the layer. Also the number of elements in the output vector.
        num_inputs: int
            The number of inputs to each neuron. Also the number of elements in the input vector.
        activation: ActivationFunction
            The activation function for the neurons.

        Returns
        -------
        Layer
            The layer of neurons.
        """
        # Generate a layer of size num_neurons
        # (each neuron has num_inputs inputs)
        #               Generate a randomly weighted
        #                      neuron for each input
        #           vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
        return Layer(
            [Neuron.generate(num_inputs, activation) for _ in range(num_neurons)]
        )

    @property
    def weights(self):
        """
        Get the weights of the layer.

        Returns
        -------
        np.ndarray
            The weights of the layer.
        """
        # Get the weights of each neuron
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
        # Get the biases of each neuron
        return np.array([neuron.bias for neuron in self.neurons])

    @weights.setter
    def weights(self, weights: np.ndarray):
        """
        Set the weights of the layer.

        Parameters
        ----------
        weights: np.ndarray
            The weights of the layer.
        """
        # Update each neuron's weights
        for neuron, weights in zip(self.neurons, weights):
            neuron.weights = weights

    @biases.setter
    def biases(self, biases: np.ndarray):
        """
        Set the biases of the layer.

        Parameters
        ----------
        biases: np.ndarray
            The biases of the layer.
        """
        # Update each neuron's bias
        for neuron, bias in zip(self.neurons, biases):
            neuron.bias = bias

