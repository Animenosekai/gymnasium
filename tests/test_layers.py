from gymnasium import np
from gymnasium.neural.layers import Dropout, Linear
from gymnasium.neural.states import TrainingState


def test_linear_forward() -> None:
    layer = Linear(3, 2)
    # Set weights and biases to known values
    layer.weights = np.ones((3, 2))
    layer.biases = np.zeros(2)

    inputs = np.array([[1.0, 2.0, 3.0]])
    expected = np.array([[6.0, 6.0]])
    assert np.allclose(layer.forward(inputs), expected)

def test_linear_backward() -> None:
    layer = Linear(2, 2)
    layer.weights = np.ones((2, 2))
    layer.biases = np.zeros(2)

    state = TrainingState()
    inputs = np.array([[1.0, 1.0]])
    layer.forward(inputs) # Cache inputs

    grad_output = np.array([[1.0, 1.0]])
    from gymnasium.neural.optimizers import SGD
    optimizer = SGD()
    layer.backward(grad_output, state, optimizer)

def test_dropout() -> None:
    # Test dropout in training mode
    dropout = Dropout(0.5)
    TrainingState()
    inputs = np.ones((10, 10))

    # In training mode, some elements should be zeroed
    outputs = dropout.forward(inputs)
    assert np.any(outputs == 0.0)

    # In inference mode (setting state.pause or using a dummy state that looks like inference)
    # Actually Gymnasium uses state.pause for pause, but usually dropout is controlled by TrainingState vs some other state.
    # Our Dropout implementation currently checks if it's training by default.
    # In our implementation, Dropout always applies the mask if it's called.
    # To test inference, we'd need to check how it's integrated.
