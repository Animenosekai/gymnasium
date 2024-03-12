"""
The neural network architecture.

Note
----
- **What is a neural network?**  
  A neural network is a machine learning model that is inspired by the human
brain. It consists of layers of neurons. Each neuron takes in some inputs,
performs a computation, and outputs a value. The output of one neuron is
passed as input to the next layer of neurons. The output of the last layer
is the output of the network.
- **What is a neuron?**  
  A neuron is a computational unit that takes in some inputs, performs a
computation, and outputs a value. The inputs to a neuron are multiplied by
weights, summed together, and passed through an activation function. The
output of the activation function is the output of the neuron.
- **What is an activation function?**  
  An activation function is a function that takes in a value and outputs a
value. The activation function is applied to the sum of the weighted inputs
to the neuron. The activation function is generally a sigmoid function.
- **Why do we use an activation function?**  
  We use an activation function because it allows the network to learn
non-linear functions.
- **What is a layer?**  
  A layer is a collection of neurons. The inputs to a layer are passed as
inputs to each neuron in the layer. The outputs of the neurons in the layer
are the outputs of the layer.
- **What is a network?**  
  A network is a collection of layers. The inputs to the network are passed as
inputs to the first layer. The outputs of the last layer are the outputs of
the network.
- **What is back propagation?**  
  Backpropagation is an algorithm for computing the gradients of the loss with
respect to the parameters of the network. The gradients of the loss with
respect to the parameters are used to update the parameters of the network
using gradient descent.
- **What is gradient descent?**  
  Gradient descent is an algorithm for updating the parameters of the network
using the gradients of the loss with respect to the parameters of the network.
The parameters are updated by subtracting the gradients of the loss with
respect to the parameters of the network multiplied by the learning rate from
the parameters of the network.
- **What is a loss function?**  
  A loss function is a function that takes in the output of the network and the
expected output of the network and outputs a value. The loss function is used
to measure the performance of the network.
- **What is a cost function?**  
  A cost function is a function that takes in the output of the network and the
expected output of the network and outputs a value. The cost function is used
to measure the performance of the network.
- **What is a metric?**  
  A metric is a function that takes in the output of the network and the
expected output of the network and outputs a value. The metric is used to
measure the performance of the network.
- **What is a hyperparameter?**  
  A hyperparameter is a parameter that is set before training the network.
Examples of hyperparameters are the number of layers in the network, the
number of neurons in each layer, the learning rate, and the number of epochs.
- **What is a weight?**  
  A weight is a parameter that is learned during training. The weights are
multiplied by the inputs to the neuron.
- **What is a bias?**  
  A bias is a parameter that is learned during training. The bias is added to
the weighted inputs to the neuron.
- **What is a learning rate?**  
  A learning rate is a hyperparameter that is set before training the network.
The learning rate is used to update the parameters of the network using
gradient descent.
- **What is an epoch?**  
  An epoch is a hyperparameter that is set before training the network. The
number of epochs is the number of times the network is trained on the entire
training set.
- **What is a mini-batch?**  
  A mini-batch is a hyperparameter that is set before training the network.
The size of the mini-batches is the number of examples in each mini-batch.
- **Why do we use mini-batches?**  
  We use mini-batches because it is faster to compute the gradients of the loss
with respect to the parameters of the network using mini-batches than it is
to compute the gradients of the loss with respect to the parameters of the
network using the entire training set.
- **What is a training set?**  
  A training set is a set of examples that is used to train the network.
- **What is a validation set?**  
  A validation set is a set of examples that is used to validate the network
during training.
- **What is a test set?**  
  A test set is a set of examples that is used to test the network after
training.
"""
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
        batch_size: AdaptiveParameter[int, TrainingState] = 1,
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
        state.hyper.set_batch_size(batch_size)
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
            for batch in state.sets.training.batches(state.hyper.batch_size):
                state.batch += 1
                report.new_batch(state)
<<<<<<< HEAD
                b = self.backprop(batch)
                report.log(state, list(b[0]), list(b[1]))
                for layer, weights_diff, bias_diff in zip(
                    self.layers, *self.backprop(batch)
                ):
                    # report.log(state, "Weights Gradient", weights_diff)
                    # report.log(state, "Bias Gradient", bias_diff)
                    # input("Press enter to continue")
=======
                for layer, weights_diff, bias_diff in zip(
                    self.layers, *self.backprop(batch)
                ):
>>>>>>> main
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
        self, training_set: Set, regularization: RegularizationMethod = Disabled
    ) -> typing.Tuple[typing.Iterable, typing.Iterable]:
        """
        Compute the gradients.

        Parameters
        ----------
        training_set: Set | neural.set.Set
            The training set.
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
        outputs = [training_set.inputs]
        for index, layer in enumerate(self.layers):
            # print("Layer", index)
            # print("Outputs shapes", [output.shape for output in outputs])
            outputs.append(layer.forward(outputs[-1]))
        # Then we go backwards through the network
        # and compute the gradients of the weights and biases
        weights_diff = []
        bias_diff = []
        # outputs[-1] represents the output of the network
<<<<<<< HEAD
        outputs_diff = np.square(training_set.expected-outputs[-1])
        last_weights = self.layers[-1].weights
        for layer, output in zip(reversed(self.layers), reversed(outputs)):
            # Because we use mini-batches, we need to average the gradients
            # weights_diff.append(np.sum(np.dot(output.T, outputs_diff)) / inputs_length + l2_lambda * layer.weights)
            # Maybe change the `axis` parameter ?
            # weights_diff.append(np.mean(np.dot(output.T, outputs_diff), axis=1))
            weights_diff.append(np.mean(np.matmul(output.T, outputs_diff, axis=1)))
            bias_diff.append(np.mean(outputs_diff, axis=1))
            #last_outputs_diff = outputs_diff
            outputs_diff = layer.error(outputs_diff, last_weights, output)
            # print("Diff", last_outputs_diff)
            # print("Diff", outputs_diff)
            # print("Diff", last_outputs_diff != outputs_diff)
            last_weights = layer.weights
        return (reversed(weights_diff), reversed(bias_diff))

    def loss(self, set: Set, output: typing.Optional[np.ndarray] = None) -> float:
=======
        # Here we should compute the `loss` function
        outputs_diff = outputs[-1] - training_set.expected
        last_weights = self.layers[-1].weights
        for layer, output in zip(reversed(self.layers[:-1]), reversed(outputs[:-1])):
            # Because we use mini-batches, we need to average the gradients
            # weights_diff.append(np.sum(np.dot(output.T, outputs_diff)) / inputs_length + l2_lambda * layer.weights)
            # Maybe change the `axis` parameter ?
            weights_diff.append(np.mean(np.dot(output.T, outputs_diff), axis=1))
            bias_diff.append(np.mean(outputs_diff, axis=1))
            last_outputs_diff = outputs_diff
            outputs_diff = layer.error(outputs_diff, last_weights, output)
            print("Diff", last_outputs_diff)
            print("Diff", outputs_diff)
            print("Diff", last_outputs_diff != outputs_diff)
            last_weights = layer.weights
        return (reversed(weights_diff), reversed(bias_diff))

    def loss(self, set: Set) -> float:
>>>>>>> main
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
<<<<<<< HEAD
        output = output or self.forward(set.inputs)
=======
        output = self.forward(set.inputs)
>>>>>>> main
        return np.mean(np.sum(np.square(set.expected - output), axis=1))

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

