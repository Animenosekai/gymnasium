"""
What is a neuron?
=================
A neuron is a computational unit that takes in some inputs, performs a
computation, and outputs a value. The inputs to a neuron are multiplied by
weights, summed together, and passed through an activation function. The
output of the activation function is the output of the neuron.
"""
import dataclasses

import numpy as np
from gymnasium.neural.activations import ActivationFunction, Sigmoid


@dataclasses.dataclass
class Neuron:
    """A neuron in a neural network"""

    weights: np.ndarray
    "The weights of the neuron. These are a bunch of parameters to be tweaked by the neural network gradually to fit to the learnt inputs."
    bias: float
    "The bias of the neuron. This is another parameter to be tweaked by the neural network."
    activation: ActivationFunction = Sigmoid
    "The activation function of the neuron. This changes the output of the neuron."

    def forward(self, inputs: np.ndarray) -> np.ndarray:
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
        #                                            Applying the weights and  Adding the
        #                      Activate            flattening to single value        bias
        #                      vvvvvvvv             vvvvvvvvvvvvvvvvvvvvvvvvv   vvvvvvvvv
        return self.activation.activate(np.array(np.dot(inputs, self.weights) + self.bias))

    # This allows us to call the neuron like a function.
    # Example
    # -------
    # neuron = Neuron(...)
    # output = neuron(inputs)
    __call__ = forward

    def update(self, weight_error: np.ndarray, bias_error: float, learning_rate: float):
        """
        Update the weights and bias of the neuron.

        Parameters
        ----------
        weight_error: float
            The error for the weight.
        bias_error: float
            The error for the bias.
        learning_rate: float
            The learning rate of the neuron.
        """
        weight = self.weights[0]
        bias = self.bias
        self.weights -= learning_rate * weight_error
        self.bias -= learning_rate * bias_error
        new_weight = self.weights[0]
        new_bias = self.bias
        _ = True

    @staticmethod
    def generate(num_inputs: int, activation: ActivationFunction = Sigmoid) -> "Neuron":
        """
        Generate a neuron.

        Parameters
        ----------
        num_inputs: int
            The number of inputs to the neuron.
        activation: ActivationFunction
            The activation function for the neuron.

        Returns
        -------
        Neuron
            The neuron.
        """
        #              Generating a random weight       Generating a
        #                          for each input        random bias
        #                       vvvvvvvvvvvvvvvvv            vvvvvvv 
        return Neuron(np.random.randn(num_inputs), np.random.randn(), activation)

