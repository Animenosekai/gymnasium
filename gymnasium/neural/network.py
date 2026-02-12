import typing
import uuid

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
        loss_func: type[LossFunction] | LossFunction = MeanSquareLoss,
        optimizer: type[Optimizer] | Optimizer = Adam,
    ) -> None:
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
        self.layers: list[Layer] = list(layers)
        "The layers of the network"
        self.loss_func: LossFunction = (
            loss_func() if isinstance(loss_func, type) else loss_func
        )
        "The activation function for the output of the network"
        self.optimizer: Optimizer = (
            optimizer() if isinstance(optimizer, type) else optimizer
        )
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
                1 - float(validation_set),
                float(validation_set),
            )
        else:
            state.sets.training = training_set
            state.sets.validation = validation_set
        state.hyper.set_epochs(epochs)
        state.hyper.set_batch_size(batch_size)
        report.finished_input_validation(state)
        import time

        while state.hyper.epochs - state.epoch > 0:
            if state.stop:
                break

            # An epoch is a single pass through the training data
            state.epoch += 1
            report.new_epoch(state)
            # We first shuffle the training data so that the mini-batches are
            # The permutation is different for each epoch
            if state.sets.training:
                state.sets.training.shuffle()
            state.batch = 0
            training_batches = (
                state.sets.training.batches(state.hyper.batch_size)
                if state.sets.training
                else []
            )
            for batch in training_batches:
                if state.stop:
                    break

                while state.pause:
                    if state.stop:
                        break
                    time.sleep(0.1)

                if state.save_path:
                    self.dump(state.save_path)
                    state.save_path = None

                state.batch += 1
                report.new_batch(state)
                self.backprop(batch, state, regularization)

            if state.stop:
                break

            # compute validation loss and accuracy
            if state.sets.validation:
                report.calculating_loss(state)
                state.losses.append(self.loss(state.sets.validation))
                report.new_loss(state)
                report.calculating_accuracy(state)
                state.accuracies.append(self.accuracy(state.sets.validation))
                report.new_accuracy(state)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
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
    ) -> t.Tensor:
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
        t.Tensor
            The gradient.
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
        l = self.loss_func.compute(set.expected, self.forward(set.inputs))
        return float(np.mean(l))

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

    def _get_serializable_structure(self) -> dict[str, typing.Any]:
        """Internal method to create a serializable dictionary of the network structure."""
        structure: dict[str, typing.Any] = {
            "version": "1.0",
            "loss_func": {
                "module": self.loss_func.__module__,
                "name": self.loss_func.__name__
                if isinstance(self.loss_func, type)
                else self.loss_func.__class__.__name__,
            },
            "optimizer": {
                "module": self.optimizer.__module__,
                "name": self.optimizer.__name__
                if isinstance(self.optimizer, type)
                else self.optimizer.__class__.__name__,
            },
            "layers": [],
        }

        for layer in self.layers:
            layer_info: dict[str, typing.Any] = {
                "class": layer.__class__.__name__,
                "module": layer.__module__,
                "id": str(layer.id) if isinstance(layer.id, uuid.UUID) else layer.id,
                "config": {},
            }
            # Extract basic config (non-array attributes)
            from gymnasium.differentiable import Differentiable

            for key, value in layer.__dict__.items():
                if key in ["weights", "biases", "_id", "cache"]:
                    continue
                if (
                    isinstance(
                        value,
                        (
                            int,
                            float,
                            str,
                            bool,
                            list,
                            tuple,
                            dict,
                            type,
                            Differentiable,
                        ),
                    )
                    or value is None
                ):
                    # If it's a type (like a class) or a Differentiable instance, store its class info
                    if isinstance(value, (type, Differentiable)):
                        cls_obj = value if isinstance(value, type) else value.__class__
                        layer_info["config"][key] = {
                            "type": "class",
                            "module": cls_obj.__module__,
                            "name": cls_obj.__name__,
                        }
                    else:
                        layer_info["config"][key] = value

            structure["layers"].append(layer_info)
        return structure

    def dumps(self) -> bytes:
        """Dumps the network to a robust, safe byte format using NumPy."""
        import io
        import json

        buffer = io.BytesIO()
        structure = self._get_serializable_structure()

        # Collect weights and biases separately for performance
        params: dict[str, t.Tensor] = {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, "weights") and layer.weights is not None:
                params[f"layer_{i}_weights"] = layer.weights
            if hasattr(layer, "biases") and layer.biases is not None:
                params[f"layer_{i}_biases"] = layer.biases

        # Use np.savez to bundle JSON structure and binary parameters
        np.savez_compressed(buffer, structure=json.dumps(structure), **params)
        return buffer.getvalue()

    def dump(self, file: str | typing.BinaryIO) -> None:
        """Dumps the network to a file using a robust and safe format."""
        data = self.dumps()
        if isinstance(file, str):
            with open(file, "wb") as f:
                f.write(data)
        else:
            file.write(data)

    @classmethod
    def loads(cls, data: bytes) -> "Network":
        """Loads the network from robust byte format."""
        import importlib
        import io
        import json

        buffer = io.BytesIO(data)
        # allow_pickle=False for security
        with np.load(buffer, allow_pickle=False) as zip_file:
            structure = json.loads(str(zip_file["structure"].item()))

            # Reconstruct Loss and Optimizer
            def get_class(info: dict[str, str]) -> type:
                mod = importlib.import_module(info["module"])
                return typing.cast(type, getattr(mod, info["name"]))

            def get_instance(info: dict[str, str]) -> typing.Any:
                cls_obj = get_class(info)
                try:
                    return cls_obj()
                except TypeError:
                    # If it fails, maybe it's not meant to be instantiated or needs args
                    return cls_obj

            loss_func = get_instance(structure["loss_func"])
            optimizer_cls = get_class(structure["optimizer"])

            layers: list[Layer] = []
            for i, layer_info in enumerate(structure["layers"]):
                # Reconstruct layer
                mod = importlib.import_module(layer_info["module"])
                layer_cls = getattr(mod, layer_info["class"])

                # Reconstruct config
                config: dict[str, typing.Any] = {}
                for k, v in layer_info["config"].items():
                    if isinstance(v, dict) and v.get("type") == "class":
                        config[k] = get_instance(typing.cast(dict[str, str], v))
                    else:
                        config[k] = v

                # Fetch parameters
                if f"layer_{i}_weights" in zip_file:
                    config["weights"] = zip_file[f"layer_{i}_weights"]
                if f"layer_{i}_biases" in zip_file:
                    config["biases"] = zip_file[f"layer_{i}_biases"]

                # Create layer instance (assuming dataclass or standard init handles config)
                layer = layer_cls(**config)

                # Restore ID
                layer._id = layer_info["id"]
                layers.append(layer)

            # Re-initialize optimizer if it was an instance (Adam, etc.)
            # For now, we assume it's the class or a default instance
            return cls(
                layers=layers,
                loss_func=typing.cast(type[LossFunction], loss_func),
                optimizer=typing.cast(type[Optimizer], optimizer_cls),
            )

    @classmethod
    def load(cls, file: str | typing.BinaryIO) -> "Network":
        """Loads the network from a file using a robust and safe format."""
        if isinstance(file, str):
            with open(file, "rb") as f:
                return cls.loads(f.read())
        return cls.loads(file.read())
