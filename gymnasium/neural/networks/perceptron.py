import numpy as np


class Perceptron:
    def __init__(self, input_size, learning_rate=0.01, epochs=100):
        """
        Parameters
        ----------
        input_size
        learning_rate: default = 0.01
        epochs: default = 100
        """
        self.weights = np.zeros(input_size + 1)  # +1 for bias
        self.learning_rate = learning_rate
        self.epochs = epochs

    def activation_function(self, x):
        """
        Parameters
        ----------
        x
        """
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        """
        Parameters
        ----------
        inputs
        """
        summation = (
            np.dot(inputs, self.weights[1:]) + self.weights[0]
        )  # Weighted sum + bias
        return self.activation_function(summation)

    def train(self, training_inputs, labels):
        """
        Parameters
        ----------
        training_inputs
        labels
        """
        for _ in range(self.epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                self.weights[1:] += self.learning_rate * (label - prediction) * inputs
                self.weights[0] += self.learning_rate * (
                    label - prediction
                )  # Update bias

