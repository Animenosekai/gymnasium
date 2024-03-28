"""
What is a layer?
================
A layer is a collection of neurons. The inputs to a layer are passed as
inputs to each neuron in the layer. The outputs of the neurons in the layer
are the outputs of the layer.
"""
import dataclasses
import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.activations import ActivationFunction, Sigmoid
from gymnasium.neural.neuron import Neuron


@dataclasses.dataclass
class Layer:
    """A layer of neurons in a neural network"""

    neurons: typing.List[Neuron]
    "The neurons in the layer."

    def forward(self, input: t.Vector) -> t.Vector:
        """
        Compute the output of the layer.

        Parameters
        ----------
        inputs: ForwardRef('t.Vector') | ForwardRef('t.VectorArray') | np.ndarray
            The input to the layer. Each input is a vector of different features.

        Returns
        -------
        np.ndarray
            The output of the layer.
        """
        # Compute the output of each neuron
        # This returns what the current neurons think the output should be
        # For each vector in the array, compute the `forward` function
        return np.array([neuron.forward(input) for neuron in self])

    # This allows us to call the layer like a function.
    # Example
    # -------
    # layer = Layer(...)
    # outputs = layer(inputs)
    __call__ = forward

    def update(
        self, weight_errors: t.Array2D, bias_errors: t.Array1D, learning_rate: t.Number
    ):
        """
        Update the weights and biases of the layer.
        Also called backpropagation.

        Parameters
        ----------
        weight_errors: np.ndarray | np.ndarray[np.ndarray] | t.Array2D
            The errors for the weights.
            One array for each neuron.
        bias_errors: np.ndarray | t.Array1D
            The errors of the layer.
            One value for each neuron.
        learning_rate: float | t.Number
            The learning rate of the layer.
        """
        # Update each neuron with its error
        for neuron, weight_error, bias_error in zip(self, weight_errors, bias_errors):
            weight_error: t.Array1D
            bias_error: t.Scalar
            neuron.update(weight_error, bias_error, learning_rate)

    # def error(self, diff: np.ndarray, last_weights: np.ndarray, output: np.ndarray):
    #     """
    #     Compute the error for the previous layer

    #     Parameters
    #     ----------
    #     diff: np.ndarray
    #     last_weights: np.ndarray
    #     output: np.ndarray
    #     """
    #     # output2_diff == np.dot(output3 - expected, layer3.weights.T) * relu_prime(output2)
    #     # return np.dot(diff, last_weights.T) * [neuron.activation.derivative(output) for neuron in self.neurons]
    #     # return np.dot(diff, last_weights.T) * self.neurons[0].activation.derivative(output)
    #     # print("shape", output.shape)
    #     # print("derivative", self.neurons[0].activation.derivative(output).shape)
    #     return np.dot(diff, last_weights.T) * self.neurons[0].activation.derivative(
    #         output
    #     )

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
    def weights(self) -> t.Array2D:
        """
        Get the weights of the layer.

        Returns
        -------
        t.Array2D
        np.ndarray
            The weights of the layer.
        """
        # Get the weights of each neuron
        return np.array([neuron.weights for neuron in self])

    @property
    def biases(self) -> t.Array1D:
        """
        Get the biases of the layer.

        Returns
        -------
        t.Array1D
        np.ndarray
            The biases of the layer.
        """
        # Get the biases of each neuron
        return np.array([neuron.bias for neuron in self])

    @weights.setter
    def weights(self, weights: t.Array2D):
        """
        Set the weights of the layer.

        Parameters
        ----------
        weights: np.ndarray | t.Array2D
            The weights of the layer.
        """
        # Update each neuron's weights
        for neuron, weights in zip(self, weights):
            neuron.weights = weights

    @biases.setter
    def biases(self, biases: t.Array1D):
        """
        Set the biases of the layer.

        Parameters
        ----------
        biases: np.ndarray | t.Array1D
            The biases of the layer.
        """
        # Update each neuron's bias
        for neuron, bias in zip(self, biases):
            neuron.bias = bias

    def __iter__(self):
        """An iterator over neurons"""
        return iter(self.neurons)

