import dataclasses

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.layer import Layer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState


def dropout(tensor: t.Tensor, probability=0.5):
    """
    Zeros elements from a ``Tensor`` with a probability ``probability``.

    Parameters
    ----------
    tensor: t.Tensor
    probability: default = 0.5
    t
    """
    # Randomly generates number following a uniform distribution between [0, 1]
    probabilities = np.random.uniform(low=0.0, high=1.0, size=tensor.shape)
    # Generate a mask of (0, 1). 0 means probabilities[index] > probability, 1 else.
    mask = np.where(probabilities > probability, 0, 1)
    # Applies the mask to the tensor to get the dropout (elementwise multiplication)
    return t * mask


@dataclasses.dataclass
class Dropout(Layer):
    """
    Applies a ``dropout`` to an input ``Tensor`` with probability ``probability``.
    The effect of this layer is to zeros elements of the incoming tensors,
    and cancel some neighbours effect / interactions from one layer to another.
    """

    probability: float = 0.5

    def forward(self, inputs):
        """
        Parameters
        ----------
        inputs
        """
        scale = 1 / (1 - self.probability) if self.probability < 1 else 0
        return scale * dropout(inputs, self.probability)

    def backward(
        self,
        errors,
        state: TrainingState,
        optimizer: Optimizer,
    ):
        """
        Parameters
        ----------
        errors: np.ndarray
        state: TrainingState
        optimizer: Optimizer

        Returns
        -------
        np.ndarray
        """
        return errors

