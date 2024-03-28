import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.activations import Identity
from gymnasium.neural.losses import LossFunction, MeanSquaredError
from gymnasium.neural.layer import Layer
from gymnasium.neural.regularizations import (Disabled, Regularization,
                                              RegularizationMethod)
from gymnasium.neural.report import (Reporter, TrainingReport, VoidReport,
                                     reportable)
from gymnasium.neural.set import Set
from gymnasium.neural.states import TrainingState

# Constants
EPSILON = 1e-07


class Network:
    """A simple neural network"""

    def __init__(self, layers: typing.Iterable[Layer], loss_func: LossFunction = MeanSquaredError):
        """
        Initialize the network.

        Parameters
        ----------
        layers: Iterable | list
            The layers of the network.
        loss: LossFunction
        """
        self.layers = list(layers)
        "The layers of the network"
        self.loss_func = loss_func
        "The activation function for the output of the network"

    @reportable(TrainingState)
    def train(
        self,
        state: TrainingState,
        training_set: Set,
        epochs: t.AdaptiveParameter[int, TrainingState],
        validation_set: typing.Union[Set, float] = 0.2,
        learning_rate: t.AdaptiveParameter[t.Number, TrainingState] = 0.01,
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
        # FIXME@NOBATCH
        state.hyper.set_batch_size(len(state.sets.training))
        while state.hyper.epochs - state.epoch > 0:
            # An epoch is a single pass through the training data
            state.epoch += 1
            report.new_epoch(state)
            # We first shuffle the training data so that the mini-batches are
            # The permutation is different for each epoch
            state.sets.training.shuffle()
            state.batch = 0
            for single_input, expected in state.sets.training:
                state.batch += 1
                report.new_batch(state)
                for layer, weights_diff, bias_diff in zip(
                    self.layers,
                    *self.backprop(single_input=single_input, expected=expected)
                ):
                    layer.update(weights_diff, bias_diff, state.hyper.learning_rate)
            # compute validation loss and accuracy
            report.calculating_loss(state)
            state.losses.append(self.loss(state.sets.validation))
            report.new_loss(state)
            report.calculating_accuracy(state)
            state.accuracies.append(self.accuracy(state.sets.validation))
            report.new_accuracy(state)

    def forward(self, inputs: t.Vector):
        """
        Compute the output of the network.

        Parameters
        ----------
        inputs: np.ndarray | t.Vector
            The input to the network

        Returns
        -------
        np.ndarray
            The output of the network.
        """
        # Chaining the layers
        for layer in self.layers:
            inputs = layer.forward(inputs)
        # The value returned by the `forward` of the last layer
        # is the output of the network
        return inputs

    def backprop(
        self,
        single_input: t.Vector,
        expected: t.Vector,
        regularization: RegularizationMethod = Disabled,
    ) -> typing.Tuple[typing.Iterable, typing.Iterable]:
        """
        Compute the gradients.

        Parameters
        ----------
        single_input: np.ndarray | t.Vector
            The input to train on.
        expected: np.ndarray | t.Vector
        regularization: RegularizationMethod
            The regularization method.

        Returns
        -------
        tuple
            The gradients of the weights.
            The gradients of the biases.
        """
        # Outputs is a list of vectors
        # Note: The shape of `outputs` is (num_of_layers, size_of_vector)
        outputs: typing.List[t.Vector] = [single_input]
        for layer in self.layers:
            outputs.append(layer.forward(outputs[-1]))
        # Then we go backward through the network
        # and compute the gradients of the weights and biases
        weights_diff = []
        bias_diff = []
        outputs_diff = np.atleast_2d(self.loss_func.differentiate(outputs[-1], expected))
        last_weights = self.layers[-1].weights
        for layer, output in zip(reversed(self.layers), reversed(outputs[:-1])):
            # TODO: Remember to add the regularization and activation derivative
            # weights_diff.append(np.dot(output.T, outputs_diff))
            # import numpy as np
            weights_diff.append(np.atleast_2d(output.T@outputs_diff))
            # bias_diff.append(outputs_diff)
            bias_diff.append(outputs_diff)
            # outputs_diff = np.dot(outputs_diff, last_weights.T)
            outputs_diff = outputs_diff@last_weights.T
            last_weights = layer.weights
        return (reversed(weights_diff), reversed(bias_diff))

    def loss(self, set: Set):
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
        return self.loss_func.compute(set.expected, self.forward(set.inputs))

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
        return np.mean(np.argmax(outputs, axis=0) == np.argmax(set.expected, axis=0))
    
    def recall(self, set: Set) -> float:
        return 1.0
    
    def precision(self, set: Set) -> float:
        return 1.0

    predict = forward
    __call__ = forward

    def dumps(self):
        """"""
        pass

    def dump(self, file):
        """
        Parameters
        ----------
        file
        """
        pass

    @classmethod
    def loads(self, data: bytes):
        """
        Parameters
        ----------
        data: bytes
        """
        pass

    @classmethod
    def load(self, file):
        """
        Parameters
        ----------
        file
        """
        pass

