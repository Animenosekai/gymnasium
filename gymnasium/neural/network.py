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
import uuid

import numpy as np
from gymnasium.neural.activations import ActivationFunction, ReLU
from gymnasium.neural.layer import Layer
from gymnasium.neural.report import Report, SessionType
from gymnasium.neural.reports.console import ConsoleReport


class Network:
    """A simple neural network"""

    def __init__(
        self,
        layers: typing.List[Layer],
        activation: ActivationFunction = ReLU,
        report: Report = ConsoleReport(),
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
        self.report = report
        "The reporter for the network"

    def train(
        self,
        inputs: np.ndarray,
        expected: np.ndarray,
        epochs: int,
        batch_size: int | None = None,
        learning_rate: float = 0.001,
        inputs_validation: typing.Union[np.ndarray, float] = 0.1,
        expected_validation: typing.Optional[np.ndarray] = None,
    ):
        """
        Train the network.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of input elements
        expected: np.ndarray
            The training labels, an array of output elements, where each output
            is at the same index as the corresponding input.
            (Note that this implies that the number of inputs and outputs must
            be the same)
        epochs: int
            The number of epochs to train for.
            This is the number of times the network is trained on the entire
            training set.
        batch_size: int, default = None
            The size of the mini-batches. If None, then the size of the
            mini-batches is the size of the training data (i.e. there is no
            mini-batch)
        learning_rate: float, default = 0.001
            The learning rate. This is the rate at which the parameters of the
            network are updated.
        inputs_validation: ForwardRef('np.ndarray') | float, default = 0.1
            The validation data, which is used to know of how well the network
            is performing during training.
            If this is a float, then the validation data is a random subset of
            the training data, where the size of the subset is the float
            multiplied by the size of the training data.
        expected_validation: ForwardRef('np.ndarray') | NoneType | np.ndarray, default = None
            The validation expected outputs, which is used to know of how well
            the network is performing during training.
            (Note that this implies that the number of inputs and outputs must
            be the same)
            If `inputs_validation` is a float, then this should be None.
        """
        # Handhsaking with the reporter
        session = uuid.uuid1()
        self.report.handshake(session, SessionType.TRAINING)
        self.report.input_validation(session)
        if isinstance(inputs_validation, float):
            training_size = inputs.shape[0]
            validation_size = int(inputs_validation * training_size)
            # Making a random permutation of the training data
            permutation = np.random.permutation(training_size)
            # Taking the first `validation_size` elements of the permutation
            validation = inputs[permutation[:validation_size]]
            validation_output = expected[permutation[:validation_size]]
            # The rest is left as for training
            inputs = inputs[permutation[validation_size:]]
            expected = expected[permutation[validation_size:]]
        else:
            # If `inputs_validation` is not a float, then it must be an array of elements
            validation: np.ndarray = inputs_validation
            validation_output = expected_validation
            # Checking that the inputs and outputs are the same size
            if not isinstance(validation_output, np.ndarray):
                raise TypeError(
                    f"`expected_validation` must be an np.ndarray, not {type(expected_validation)}"
                )
            if inputs.shape[0] != expected.shape[0]:
                raise ValueError(
                    f"The number of inputs ({inputs.shape[0]}) must be the same as the number of outputs ({expected.shape[0]})"
                )
            if validation.shape[0] != validation_output.shape[0]:
                raise ValueError(
                    f"The number of validation inputs ({validation_output.shape[0]}) must be the same as the number of validation outputs ({validation_output.shape[0]})"
                )
            if inputs.shape[1] != validation.shape[1]:
                raise ValueError(
                    f"The elements of `inputs` and `inputs_validation` must have the same size, not {inputs.shape[1]} and {validation.shape[1]}"
                )
            if expected.shape[1] != validation_output.shape[1]:
                raise ValueError(
                    f"The elements of `expected` and `expected_validation` must have the same size, not {expected.shape[1]} and {validation_output.shape[1]}"
                )
        self.report.finished_input_validation(session)
        # Number of examples to use for training and validating
        training_size = inputs.shape[0]
        validation_size = validation.shape[0]
        # The size of an element
        element_size = inputs.shape[1]
        # If there is no mini-batch, then the size of the mini-batch is the size of the training data
        batch_size = batch_size or training_size
        for epoch in range(1, epochs + 1):
            # An epoch is a single pass through the training data
            print(f"Epoch {epoch}/{epochs}")
            # We first shuffle the training data so that the mini-batches are
            # The permutation is different for each epoch
            permutation = np.random.permutation(training_size)
            inputs = inputs[permutation]
            expected = expected[permutation]
            # Split training data into mini-batches
            # A batch is simply a subset of the training data
            # This helps compute the gradients faster because we don't have to
            # compute the gradients for the entire training data at once
            for batch in range(0, training_size, batch_size):
                # `batch` here refers to the number of the batch (i.e. the index of the batch)
                # for the current epoch.
                # Taking an extract of the elements, with the size of the batch.
                inputs_batch = inputs[batch : batch + batch_size]
                expected_batch = expected[batch : batch + batch_size]
                for layer, weights_diff, bias_diff in zip(
                    self.layers, *self.backprop(inputs_batch, expected_batch)
                ):
                    layer.update(inputs_batch, weights_diff, learning_rate)
            # compute training and validation loss
            loss = self.loss(inputs, expected)
            loss_validation = self.loss(validation, validation_output)
            print(f"Loss: {loss:.4f}, Loss validation: {loss_validation:.4f}")

    def forward(self, input: np.ndarray):
        """
        Compute the output of the network.

        Parameters
        ----------
        input: np.ndarray
            The input to the network, an array of shape (n, m) where n is the
            number of inputs and m is the number of examples.

        Returns
        -------
        np.ndarray
            The output of the network, an array of shape (k, m) where k is the
            number of outputs and m is the number of examples.
        """
        for layer in self.layers:
            input = layer.forward(input)
        return self.activation.activate(input)

    def backprop(
        self, inputs: np.ndarray, expected: np.ndarray
    ) -> typing.Tuple[typing.Iterable, typing.Iterable]:
        """
        Compute the gradients.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.

        Returns
        -------
        tuple
            The gradients of the weights.
            The gradients of the biases.
        """
        # The size of the training set
        inputs_length = inputs.shape[0]
        # We go forward through the network
        # and keep track of each layer's output
        outputs = [inputs]
        for layer in self.layers:
            outputs.append(layer.forward(outputs[-1]))
        # Then we go backwards through the network
        # and compute the gradients of the weights and biases
        weights_diff = []
        bias_diff = []
        # outputs[-1] represents the output of the network
        # Here we should compute the `loss` function
        outputs_diff = outputs[-1] - expected
        # Note: The reason why we can't use reversed on `zip` is because `zip`
        # is a generator, and it can zip an infinite number of elements.
        # Though less efficient, that's all we can do
        for layer, output in zip(reversed(self.layers), reversed(outputs)):
            weights_diff.append(np.dot(outputs_diff, output.T) / inputs_length)
            bias_diff.append(np.mean(outputs_diff, axis=1, keepdims=True))
            outputs_diff = layer.error(output, outputs_diff)
        return (reversed(weights_diff), reversed(bias_diff))

    def loss(self, inputs: np.ndarray, expected: np.ndarray) -> float:
        """
        Compute the loss.

        Parameters
        ----------
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.

        Returns
        -------
        float
            The loss.
        """
        m = inputs.shape[1]
        A = self.forward(inputs)
        return -np.sum(expected * np.log(A)) / m

    def accuracy(self, outputs: np.ndarray, expected: np.ndarray) -> float:
        """
        Compute the accuracy.

        Parameters
        ----------
        outputs: np.ndarray
        expected: np.ndarray
            The training labels, an array of shape (k, m) where k is the number
            of outputs and m is the number of examples.
        inputs: np.ndarray
            The training data, an array of shape (n, m) where n is the number
            of inputs and m is the number of examples.

        Returns
        -------
        float
            The accuracy.
        """
        return np.mean(np.argmax(outputs, axis=0) == np.argmax(expected, axis=0))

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
        A = self.forward(inputs)
        return np.argmax(A, axis=0)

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

