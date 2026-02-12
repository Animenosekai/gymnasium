from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class Disabled(Regularization):
    def factor(self, state: TrainingState) -> int:
        """
        Parameters
        ----------
        state: TrainingState
        """
        return 0

    def bias(self, state: TrainingState, layer: WeightedLayer) -> int:
        """
        Parameters
        ----------
        state: TrainingState
        layer: Layer
        """
        return 0


NoRegularization = Disabled
NoRegularizer = Disabled
