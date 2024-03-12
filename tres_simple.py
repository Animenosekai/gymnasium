import numpy as np
from gymnasium.neural.activations import Identity, Sigmoid
from gymnasium.neural.layer import Layer
from gymnasium.neural.network_nobatch import Network
from gymnasium.neural.set import Set
from gymnasium.neural.reports.console import ConsoleReport
from gymnasium.neural.states import TrainingState

def proportional_learning_rate(state: TrainingState) -> float:
    # return .02
    return .1

SIZE = 19
# x = np.random.random_integers(1, SIZE, SIZE)
x = np.arange(SIZE)
x = np.array([[i] for i in x])

train_set, test_set = Set(x, 2 * x).partition(0.9, 0.1)

network = Network([
    Layer.generate(1, 1, activation=Identity)
])

network.train(train_set, 100,
              report=ConsoleReport(),
              learning_rate=proportional_learning_rate)

print("Done training!")
print()
print("Test on input 0")
print("-" * len("Test on input 0"))
print(test_set.inputs[0], "->", network.forward(test_set.inputs[0]), "~", test_set.expected[0])
print()
print("Layer 1")
print("-" * len("Layer 1"))
print("Layer 1 Weights:", network.layers[0].weights)
print("Layer 1 Biases:", network.layers[0].biases)
print()
print("Test set")
print("-" * len("Test set"))
print("Test set loss:", network.loss(test_set))
print("Test set accuracy:", network.accuracy(test_set))

