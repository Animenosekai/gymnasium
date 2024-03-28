"""
What is a neuron?
=================
A neuron is a computational unit that takes in some inputs, performs a
computation, and outputs a value. The inputs to a neuron are multiplied by
weights, summed together, and passed through an activation function. The
output of the activation function is the output of the neuron.
"""
import dataclasses

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.activations import ActivationFunction, Identity


@dataclasses.dataclass
class Neuron:
    """A neuron in a neural network"""

    weights: t.Array1D
    "The weights of the neuron. These are a bunch of parameters to be tweaked by the neural network gradually to fit to the learnt inputs."
    bias: t.Number
    "The bias of the neuron. This is another parameter to be tweaked by the neural network."
    activation: ActivationFunction = Identity
    "The activation function of the neuron. This changes the output of the neuron."

    def forward(self, inputs: t.Vector) -> t.Scalar:
        """
        Compute the output of the neuron.

        Parameters
        ----------
        inputs: np.ndarray | t.Vector
            The input to the neuron.

        Returns
        -------
        t.Scalar
        float
            The output of the neuron.
        """
        #            Applying the weights and  Adding the
        #          flattening to single value        bias
        #           vvvvvvvvvvvvvvvvvvvvvvvvv   vvvvvvvvv
        result = np.dot(inputs, self.weights) + self.bias
        return self.activation.compute(result)

    # This allows us to call the neuron like a function.
    # Example
    # -------
    # neuron = Neuron(...)
    # output = neuron(inputs)
    __call__ = forward

    def update(
        self, weight_error: t.Array1D, bias_error: t.Number, learning_rate: t.Number
    ):
        """
        Update the weights and bias of the neuron.

        Parameters
        ----------
        weight_error: float | t.Array1D
            The error for the weight.
        bias_error: float | t.Number
            The error for the bias.
        learning_rate: float | t.Number
            The learning rate of the neuron.
        """
        # `weight_error` and `self.weights` should be of the same length
        self.weights = self.weights - weight_error * learning_rate
        self.bias -= bias_error * learning_rate

    @staticmethod
    def generate(
        num_inputs: int, activation: ActivationFunction = Identity
    ) -> "Neuron":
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

