import dataclasses
import numpy as np

from gymnasium.neural.activations import ActivationFunction, ReLU
from gymnasium.neural.layer import Layer
from gymnasium.neural.neuron import Neuron
import typing

class NeuronProxy(Neuron):
    @property
    def activation(self) -> ActivationFunction:
        return self.activation
    @activation.setter
    def activation(self, activation: ActivationFunction):
        raise ValueError("Cannot set the activation function of a single neuron in a dense layer, where all neurons have the same activation function.")

@dataclasses.dataclass
class Dense(Layer):
    """A dense layer is a fully-connected, single activation function layer."""
    weights: np.ndarray
    "The weights of the layer. These are a bunch of parameters to be tweaked by the neural network gradually to fit to the learnt inputs."
    biases: np.ndarray
    "The biases of the layer. These are another parameter to be tweaked by the neural network."
    activation: ActivationFunction = ReLU
    "The activation function of the layer. This changes the output of the layer."

    @property
    def neurons(self) -> typing.List[Neuron]: # type: ignore
        """The neurons in the layer."""
        result = NeuronsProxy([NeuronProxy(weights, bias, self.activation) for weights, bias in zip(self.weights, self.biases)])
        result.layer = self # hooking up the proxy
        return result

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
        return self.activation.activate(np.dot(inputs, self.weights) + self.biases)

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

    # def error(self, output: np.ndarray, diff: np.ndarray):
    #     # `output` is the output of the layer
    #     # `diff` is the difference between the output and the expected output
    #     return np.dot(diff, self.weights.T) * self.activation.derivative(output)
    #     return np.array(np.dot(self.weights.T, diff) * neuron.activation.derivative(output) for neuron in self.neurons)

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

class NeuronsProxy(list):
    layer: Dense
    def append(self, obj: Neuron) -> None:
        if hasattr(self, "layer"):
            obj.activation = self.layer.activation
        super().append(obj)
    def extend(self, iterable: typing.Iterable[Neuron]) -> None:
        pass
    def pop(self, index: typing.SupportsIndex = -1) -> Neuron:
        pass
    def insert(self, index: typing.SupportsIndex, object: Neuron) -> None:
        pass
    def remove(self, value: Neuron) -> None:
        pass
    def sort(self, *, key: typing.Callable[[Neuron], typing.Any], reverse: bool = False) -> None: ...
    @typing.overload
    def __getitem__(self, index: typing.SupportsIndex) -> Neuron: ...
    @typing.overload
    def __getitem__(self, index: slice) -> list[Neuron]: ...
    def __getitem__(self, index):
        pass
    @typing.overload
    def __setitem__(self, key: typing.SupportsIndex, value: Neuron) -> None: ...
    @typing.overload
    def __setitem__(self, key: slice, value: typing.Iterable[Neuron]) -> None: ...
    def __delitem__(self, key: typing.SupportsIndex | slice) -> None:
        pass
