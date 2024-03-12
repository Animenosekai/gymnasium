import pathlib
import pickle
import typing

import numpy as np
from gymnasium.neural.activations import ActivationFunction, Identity
from gymnasium.neural.layer import Layer
from gymnasium.neural.regularizations import (Disabled, Regularization,
                                              RegularizationMethod)
from gymnasium.neural.report import (Reporter, TrainingReport, VoidReport,
                                     reportable)
from gymnasium.neural.set import Set
from gymnasium.neural.state import State, StateType
from gymnasium.neural.states import TrainingState

# Constants
EPSILON = 1e-07
T = typing.TypeVar("T")
AdaptiveParameter = typing.Union[T, typing.Callable[[StateType], T]]
Number = typing.Union[int, float]


class Network:
    """A simple neural network"""

    def __init__(
        self, layers: typing.List[Layer], activation: ActivationFunction = Identity
    ):
        """
        Initialize the network.

        Parameters
        ----------
        layers: list
            The layers of the network.
        activation: ActivationFunction
        report: Report
        """
        self.layers = layers
        "The layers of the network"
        self.activation = activation
        "The activation function for the output of the network"

    @reportable(TrainingState)
    def train(
        self,
        state: TrainingState,
        training_set: Set,
        epochs: AdaptiveParameter[int, TrainingState],
        validation_set: typing.Union[Set, float] = 0.2,
        learning_rate: AdaptiveParameter[float, TrainingState] = 0.01,
        regularization: RegularizationMethod = Disabled,
        report: Reporter[TrainingReport] = VoidReport(),
    ):
        """
        Train the network.

        Parameters
        ----------
        training_set: Set
            The training set.
        epochs: int
            The number of epochs to train for.
            This is the number of times the network is trained on the entire
            training set.
        validation_set: Set | float, default = 0.2
            The validation set.
        batch_size: AdaptiveParameter | int, default = 1
            The size of the mini-batches. The whole batch will be passed through the network
            at once, and the average of the gradients will be used to update the weights.
        learning_rate: AdaptiveParameter | float, default = 0.001
            The learning rate. This is the rate at which the parameters of the
            network are updated.
        regularization: RegularizationMethod
            The regularization method.
        """
        report.input_validation(state)
        if isinstance(validation_set, (int, float)):
            # If `validation_set` is a float, then it must be a percentage
            # of the training data to use for validation
            state.sets.training, state.sets.validation = training_set.partition(
                1 - validation_set, validation_set
            )
        else:
            state.sets.training = training_set
            state.sets.validation = validation_set
        state.hyper.set_epochs(epochs)
        state.hyper.set_batch_size(len(state.sets.training))
        state.hyper.set_learning_rate(learning_rate)
        report.finished_input_validation(state)
        while state.hyper.epochs - state.epoch > 0:
            # An epoch is a single pass through the training data
            state.epoch += 1
            report.new_epoch(state)
            # We first shuffle the training data so that the mini-batches are
            # The permutation is different for each epoch
            state.sets.training.shuffle()
            # Split training data into mini-batches
            # A batch is simply a subset of the training data
            # This helps compute the gradients faster because we don't have to
            # compute the gradients for the entire training data at once
            state.batch = 0
            for single_input, expected in state.sets.training:
                state.batch += 1
                report.new_batch(state)
                for layer, weights_diff, bias_diff in zip(
                    self.layers, *self.backprop(single_input=single_input, expected=expected)
                ):
                    layer.update(weights_diff, bias_diff, state.hyper.learning_rate)
            # compute validation loss and accuracy
            report.calculating_loss(state)
            state.losses.append(self.loss(state.sets.validation))
            report.new_loss(state)
            report.calculating_accuracy(state)
            state.accuracies.append(self.accuracy(state.sets.validation))
            report.new_accuracy(state)

    def forward(self, inputs: np.ndarray):
        """
        Compute the output of the network.

        Parameters
        ----------
        inputs: np.ndarray
            The input to the network

        Returns
        -------
        np.ndarray
            The output of the network.
        """
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return self.activation.activate(inputs)

    def backprop(
        self, single_input: np.ndarray, expected: np.ndarray, regularization: RegularizationMethod = Disabled
    ) -> typing.Tuple[typing.Iterable, typing.Iterable]:
        """
        Compute the gradients.

        Parameters
        ----------
        single_input: np.ndarray
            The input to train on.
        regularization: RegularizationMethod
            The regularization method.

        Returns
        -------
        tuple
            The gradients of the weights.
            The gradients of the biases.
        """
        # The size of the training set, also the batch size
        # inputs_length = inputs.shape[0]
        # We go forward through the network
        # and keep track of each layer's output
        outputs = [
            single_input # length: size of an output
        ] # length: number of layers
        for index, layer in enumerate(self.layers):
            outputs.append(layer.forward(outputs[-1]))
        # Then we go backwards through the network
        # and compute the gradients of the weights and biases
        weights_diff = []
        bias_diff = []
        # outputs[-1] represents the output of the network
        outputs_diff = self.loss_derivative(outputs[-1], expected)
        last_weights = self.layers[-1].weights
        for layer, output in zip(reversed(self.layers), reversed(outputs[:-1])):
            # TODO: Remember to add the regularization and activation derivative
            bias_diff.append(outputs_diff)
            weights_diff.append(np.dot(output.T, outputs_diff))
            outputs_diff = np.dot(outputs_diff, last_weights.T)
            last_weights = layer.weights
        return (reversed(weights_diff), reversed(bias_diff))

    def loss_function(self, output: np.ndarray, expected: np.ndarray) -> float:
        """
        Parameters
        ----------
        output: np.ndarray
        expected: np.ndarray

        Returns
        -------
        float
        """
        return np.sum(np.square(expected - output)) / len(expected)

    def loss_derivative(self, output: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        output: np.ndarray
        expected: np.ndarray

        Returns
        -------
        np.ndarray
        """
        # return output - expected
        # Derivative of `(expected - output)^2` in respect to `output`
        return -2 * (expected - output)

    def loss(self, set: Set) -> float:
        """
        Compute the loss.

        Parameters
        ----------
        set: Set
            The set to compute the loss for.

        Returns
        -------
        float
            The loss.
        """
        output = self.forward(set.inputs)
        return self.loss_function(output, set.expected)

    def accuracy(self, set: Set) -> float:
        """
        Compute the accuracy.

        Parameters
        ----------
        set: Set
            The set to compute the accuracy for.

        Returns
        -------
        float
            The accuracy.
        """
        outputs = self.forward(set.inputs)
        # return np.mean(np.argmax(outputs, axis=0) == np.argmax(set.expected, axis=0))
        return np.mean(np.argmax(outputs, axis=0) == np.argmax(set.expected, axis=0))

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
        outputs = self.forward(inputs)
        # return np.argmax(outputs, axis=0)
        return np.argmax(outputs, axis=1)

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

