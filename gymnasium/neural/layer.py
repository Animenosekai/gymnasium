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
        # Compute the output of each neuron
        # This returns what the current neurons think the output should be
        return np.array([neuron.forward(inputs) for neuron in self.neurons])

    # This allows us to call the layer like a function.
    # Example
    # -------
    # layer = Layer(...)
    # outputs = layer(inputs)
    __call__ = forward

    def update(self, inputs: np.ndarray, errors: np.ndarray, learning_rate: float):
        """
        Update the weights and biases of the layer.
        Also called backpropagation.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the layer.
        errors: np.ndarray
            The errors of the layer.
        learning_rate: float
            The learning rate of the layer.
        """
        # Update each neuron with its error
        for neuron, error in zip(self.neurons, errors):
            neuron.update(inputs, error, learning_rate)

    def error(self, output: np.ndarray, diff: np.ndarray):
        return np.array(np.dot(self.weights.T, diff) * neuron.activation.derivative(output) for neuron in self.neurons)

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
        return np.array((neuron.weights for neuron in self.neurons))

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
        return np.array((neuron.bias for neuron in self.neurons))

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

