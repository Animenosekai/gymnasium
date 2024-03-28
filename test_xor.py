from gymnasium import np
from gymnasium.neural.activations import tanh
from gymnasium.neural.network import Layer, Network
from gymnasium.neural.set import Set

# training data
train_set = Set(
    np.array([
        [
            [0, 0]
        ],
        [[0, 1]],
        [[1, 0]],
        [[1, 1]]
    ]),
    np.array([
        [[0]],
        [[1]],
        [[1]],
        [[0]]
    ])
)
# network
net = Network(
    [Layer.generate(3, 2, activation=tanh), Layer.generate(1, 3, activation=tanh)]
)
net.train(train_set, 1000, learning_rate=0.1)
out = net.predict(train_set.inputs)
print(out)

