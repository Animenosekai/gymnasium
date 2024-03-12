"""A simple neural network that can learn to classify handwritten digits from the MNIST dataset."""
import matplotlib.pyplot as plt
import numpy as np
import tqdm
from torchvision import transforms
from torchvision.datasets import MNIST

# Load the MNIST dataset
mnist_train = MNIST(
    "./mnist", train=True, download=True, transform=transforms.ToTensor()
)
mnist_test = MNIST(
    "./mnist", train=False, download=True, transform=transforms.ToTensor()
)
# Convert the training images and labels to numpy arrays
train_images = mnist_train.data.numpy().reshape(-1, 28 * 28) / 255.0
train_labels = mnist_train.targets.numpy()
# Convert the test images and labels to numpy arrays
test_images = mnist_test.data.numpy().reshape(-1, 28 * 28) / 255.0
test_labels = mnist_test.targets.numpy()


def one_hot_encode(labels, num_classes=10):
    """
    One hot encode a list of sample labels. Return a one-hot encoded vector for each label.
    : labels: List of sample Labels
    : return: Numpy array of one-hot encoded labels

    Parameters
    ----------
    labels
    num_classes: default = 10
    """
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot


# One-hot encode the labels
train_labels = one_hot_encode(train_labels)
test_labels = one_hot_encode(test_labels)
# Initialize weights and biases
# Each neuron in the layer has 784 weights (one for each pixel in the 28x28 image)
weights1 = np.random.randn(784, 128) / np.sqrt(784)
biases1 = np.zeros(128)
weights2 = np.random.randn(128, 32) / np.sqrt(128)
biases2 = np.zeros(32)
weights3 = np.random.randn(32, 10) / np.sqrt(32)
biases3 = np.zeros(10)
# Hyperparameters
epochs = 30
learning_rate = 0.001  # Decrease learning rate
batch_size = 32  # Add batch size for mini-batch gradient descent
l2_lambda = 0.01  # Add L2 regularization

# Activation function and its derivative
def sigmoid(x):
    """
    Parameters
    ----------
    x
    """
    return 1 / (1 + np.exp(-x))


def sigmoid_prime(x):
    """
    Parameters
    ----------
    x
    """
    return relu(x) * (1 - relu(x))

def relu(x):
    """
    Parameters
    ----------
    x
    """
    return np.maximum(0, x)

def relu_prime(x):
    """
    Parameters
    ----------
    x
    """
    return (x > 0).astype(float)

def softmax(x):
    """
    Parameters
    ----------
    x
    """
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

test_accuracy = []
train_loss = []
# Training loop
with tqdm.tqdm(total=epochs) as pbar:
    for epoch in range(1, epochs + 1):
        pbar.update()
        
        # Shuffle the data
        permutation = np.random.permutation(train_images.shape[0])
        train_images = train_images[permutation]
        train_labels = train_labels[permutation]
        
        # Mini-batch gradient descent
        for i in range(0, train_images.shape[0], batch_size):
            # Get mini-batch
            X_batch = train_images[i:i+batch_size]
            y_batch = train_labels[i:i+batch_size]
            # print("X_batch.shape", X_batch.shape)
            # print("y_batch.shape", y_batch.shape)
            
            # Forward pass
            z1 = np.dot(X_batch, weights1) + biases1
            a1 = sigmoid(z1)  # Use sigmoid instead of relu
            z2 = np.dot(a1, weights2) + biases2
            a2 = relu(z2)
            z3 = np.dot(a2, weights3) + biases3
            a3 = softmax(z3)
            
            # Backward pass
            outputs_diff = a3 - y_batch
            # a2 == output
            dw3 = np.dot(a2.T, outputs_diff) / batch_size + l2_lambda * weights3  # Add L2 regularization
            db3 = np.sum(outputs_diff, axis=0) / batch_size
            outputs_diff = np.dot(outputs_diff, weights3.T) * relu_prime(z2)

            dw2 = np.dot(a1.T, outputs_diff) / batch_size + l2_lambda * weights2  # Add L2 regularization
            db2 = np.sum(outputs_diff, axis=0) / batch_size
            outputs_diff = np.dot(outputs_diff, weights2.T) * sigmoid_prime(z1)  # Use sigmoid_prime instead of relu_prime

            dw1 = np.dot(X_batch.T, outputs_diff) / batch_size + l2_lambda * weights1  # Add L2 regularization
            db1 = np.sum(outputs_diff, axis=0) / batch_size
            
            # Update weights and biases
            weights1 -= learning_rate * dw1
            biases1 -= learning_rate * db1
            weights2 -= learning_rate * dw2
            biases2 -= learning_rate * db2
            weights3 -= learning_rate * dw3
            biases3 -= learning_rate * db3

        # Forward pass through both layers
        z1 = np.dot(train_images, weights1) + biases1
        a1 = sigmoid(z1)
        z2 = np.dot(a1, weights2) + biases2
        a2 = relu(z2)
        z3 = np.dot(a2, weights3) + biases3
        a3 = softmax(z3)

        # Calculate loss
        epsilon = 1e-07  # small constant
        # loss = np.mean(
        #     -train_labels * np.log(a2 + epsilon)
        #     - (1 - train_labels) * np.log(1 - a2 + epsilon)
        # )
        loss = -np.mean(np.sum(train_labels * np.log(a2 + epsilon), axis=1))
        train_loss.append(loss)

        # Forward pass through both layers for test images
        z1 = np.dot(test_images, weights1) + biases1
        a1 = sigmoid(z1)
        z2 = np.dot(a1, weights2) + biases2
        a2 = relu(z2)
        z3 = np.dot(a2, weights3) + biases3
        a3 = softmax(z3)

        # Calculate accuracy
        predictions = np.argmax(a2, axis=1)
        # Convert one-hot encoded test_labels back to original format
        test_labels_decoded = np.argmax(test_labels, axis=1)
        
        # Now compare predictions with test_labels_decoded
        accuracy = np.mean(predictions == test_labels_decoded)
        test_accuracy.append(accuracy)
        # random_image = np.random.randint(0, test_images.shape[0])
        # img = test_images[random_image].reshape(28, 28)
        # plt.imshow(img, cmap="gray")
        # plt.title(f"Prediction: {predictions[random_image]}")
        pbar.set_description(
            f"Epoch {epoch}, Loss {round(loss, 4)}, Accuracy {round(accuracy, 4)}"
        )
# Plot training loss
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(train_loss, label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss per Epoch")
plt.legend()
# Plot test accuracy
plt.subplot(1, 2, 2)
plt.plot(test_accuracy, label="Test Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Test Accuracy per Epoch")
plt.legend()
plt.tight_layout()
plt.show()

