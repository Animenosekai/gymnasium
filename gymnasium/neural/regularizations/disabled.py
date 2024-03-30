from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class Disabled(Regularization):
    @classmethod
    def factor(cls, state: TrainingState):
        """
        Parameters
        ----------
        state: TrainingState
        """
        return 0

    @classmethod
    def bias(cls, state: TrainingState, layer: WeightedLayer):
        """
        Parameters
        ----------
        state: TrainingState
        layer: Layer
        """
        return 0


NoRegularization = Disabled
NoRegularizer = Disabled

