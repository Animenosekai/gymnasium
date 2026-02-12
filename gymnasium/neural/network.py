import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.layer import Layer
from gymnasium.neural.losses import LossFunction, MeanSquareLoss
from gymnasium.neural.metric import Accuracy, Precision, Recall
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.optimizers import Adam
from gymnasium.neural.regularizations import Disabled, RegularizationMethod
from gymnasium.neural.report import Reporter, TrainingReport, VoidReport, reportable
from gymnasium.neural.set import Set
from gymnasium.neural.states import TrainingState


class Network:
    """A simple neural network"""

    def __init__(
        self,
        layers: typing.Iterable[Layer],
        loss_func: LossFunction = MeanSquareLoss,
        optimizer: Optimizer = Adam,
    ):
        """
        Initialize the network.

        Parameters
        ----------
        layers: Iterable | list
            The layers of the network.
        loss_func: LossFunction
        optimizer: Optimizer
        loss: LossFunction
        """
        self.layers = list(layers)
        "The layers of the network"
        self.loss_func = loss_func
        "The activation function for the output of the network"
        self.optimizer = optimizer
        "The optimizer for the network"

    @reportable(TrainingState)
    def train(
        self,
        state: TrainingState,
        training_set: Set,
        epochs: t.AdaptiveParameter[int, TrainingState],
        validation_set: Set | float = 0.2,
        batch_size: t.AdaptiveParameter[int, TrainingState] = 1,
        regularization: RegularizationMethod = Disabled,
        report: Reporter[TrainingReport] = VoidReport(),
    ) -> None:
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
        regularization: RegularizationMethod
            The regularization method.
        """
        report.input_validation(state)
        if isinstance(validation_set, (int, float)):
            # If `validation_set` is a float, then it must be a percentage
            # of the training data to use for validation
            state.sets.training, state.sets.validation = training_set.partition(
                1 - validation_set,
                validation_set,
            )
        else:
            state.sets.training = training_set
            state.sets.validation = validation_set
        state.hyper.set_epochs(epochs)
        state.hyper.set_batch_size(batch_size)
        report.finished_input_validation(state)
        while state.hyper.epochs - state.epoch > 0:
            # An epoch is a single pass through the training data
            state.epoch += 1
            report.new_epoch(state)
            # We first shuffle the training data so that the mini-batches are
            # The permutation is different for each epoch
            state.sets.training.shuffle()
            state.batch = 0
            for batch in state.sets.training.batches(state.hyper.batch_size):
                state.batch += 1
                report.new_batch(state)
                self.backprop(batch, state, regularization)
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
        return inputs

    def backprop(
        self,
        set: Set,
        state: TrainingState,
        regularization: RegularizationMethod = Disabled,
    ) -> tuple[typing.Iterable, typing.Iterable]:
        """
        Compute the gradients.

        Parameters
        ----------
        set: Set
        state: TrainingState
        regularization: RegularizationMethod
            The regularization method.
        inputs: np.ndarray | t.Vector
            The input to train on.
        expected: np.ndarray | t.Vector

        Returns
        -------
        tuple
            The gradients of the weights.
            The gradients of the biases.
        """
        # Outputs is a list of vectors
        # Note: The shape of `outputs` is (num_of_layers, size_of_vector)
        # outputs: typing.List[t.Vector] = [inputs]
        # for layer in self.layers:
        #     outputs.append(layer.forward(outputs[-1]))
        # Then we go backward through the network
        # and compute the gradients of the weights and biases
        output = self.forward(set.inputs)
        gradient = np.atleast_2d(self.loss_func.differentiate(output, set.expected))
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient, state, optimizer=self.optimizer)
        return gradient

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
        return Accuracy().compute(outputs, set.expected)

    def recall(self, set: Set) -> float:
        """
        Parameters
        ----------
        set: Set

        Returns
        -------
        float
        """
        outputs = self.forward(set.inputs)
        return Recall().compute(outputs, set.expected)

    def precision(self, set: Set) -> float:
        """
        Parameters
        ----------
        set: Set

        Returns
        -------
        float
        """
        outputs = self.forward(set.inputs)
        return Precision().compute(outputs, set.expected)

    predict = forward
    __call__ = forward

    def dumps(self) -> None:
        """"""

    def dump(self, file) -> None:
        """
        Parameters
        ----------
        file
        """

    @classmethod
    def loads(self, data: bytes):
        """
        Parameters
        ----------
        data: bytes
        """

    @classmethod
    def load(self, file):
        """
        Parameters
        ----------
        file
        """
