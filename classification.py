import matplotlib.pyplot as plt
import numpy as np
from gymnasium.neural.activations import ReLU, Sigmoid
from gymnasium.neural.layers import Linear, ActivationLayer
from gymnasium.neural.network import Network
from gymnasium.neural.optimizers import SGD
from gymnasium.neural.reports.console import ConsoleReport
from gymnasium.neural.set import Set
from torchvision import transforms
from gymnasium.neural.losses import CrossEntropyLoss, MeanSquareLoss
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


def one_hot_encode(labels: np.ndarray, num_classes: int = 10):
    """
    One hot encode a list of sample labels. Return a one-hot encoded vector for each label.
    : labels: List of sample Labels
    : return: Numpy array of one-hot encoded labels

    Parameters
    ----------
    labels: np.ndarray
    num_classes: int, default = 10
    """
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot


# One-hot encode the labels
train_labels = one_hot_encode(train_labels)
test_labels = one_hot_encode(test_labels)
training_set = Set(train_images, train_labels)
test_set = Set(test_images, test_labels)
network = Network(
    [
        Linear.generate(784, 100),
        ActivationLayer(ReLU),
        Linear.generate(100, 100),
        ActivationLayer(ReLU),
        Linear.generate(100, 10),
    ],
    # loss_func=CrossEntropyLoss,
    loss_func=MeanSquareLoss,
    optimizer=SGD(learning_rate=0.01),
)
network.train(training_set, epochs=20, batch_size=64, report=ConsoleReport())
network(test_set.inputs[0])
print("Done training!")
print("Loss", network.loss(test_set))
print("Accuracy", network.accuracy(test_set))
# Display the first 50 images and labels from the test set
right = 0
count = min(100, len(test_set))
for i in range(count):
    # plt.subplot(2, 5, i + 1)
    output = network.forward(test_set.inputs[i])
    print("Output:", output)
    print("Expected:", test_set.expected[i])
    if np.argmax(output) == np.argmax(test_set.expected[i]):
        right += 1
    print("Prediction:", np.argmax(output))
    print("Expected:", np.argmax(test_set.expected[i]))
    plt.subplot(10, 25, i + 1)
    plt.imshow(test_set.inputs[i].reshape(28, 28), cmap="gray")
    # plt.title(np.argmax(test_set.expected[i]))
    plt.title(str(np.argmax(output)))
    plt.axis("off")
print("Accuracy:", (right / count) * 100, "%")
# Show the plot
plt.show()
# criterion = CrossEntropyLoss()
# for epoch in range(EPOCHS):
#     # Keep track of the loss at each epoch
#     epoch_loss = 0.0
#     epoch_start = time.time()
#     # Number of batches
#     N = len(iterator)
#     # Predict for all batches
#     for idx, batch in enumerate(iterator):
#         # Gradients accumulates, therefore we need to set them to zero at each iteration
#         model.zero_grad()
#         # Get the data from the batch
#         image, label = batch
#         # Run the forward pass on the model
#         predictions = model(image)
#         # Get how far are the predictions from the truth (aka gold labels)
#         label = one_hot(label, 10).astype(int)
#         loss = criterion(predictions, label)
#         # Compute the gradient
#         loss.backward()
#         # Update the parameters
#         optimizer.step()
#         # Record the loss for plotting
#         epoch_loss += loss.item()
#         # .item() is really important, it will free the memory from the computational graph
#         # Let's plot a progress bar in the console
#         progress_bar(idx, N, "Training:")
#     # Update the history of all previous loss
#     history.append(epoch_loss / N)
#     # Check the mean loss for this loop
#     print(f"epoch: {epoch}/{EPOCHS} | loss: {epoch_loss / N:1.3E}")
# # Duration of the total training loop
# print("\ntime:", time.time() - start)
# plt.plot(history)
# plt.title("Loss on MNIST dataset")
# plt.xlabel("epochs")
# plt.ylabel("loss")

