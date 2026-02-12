---
geometry: margin=2cm
---
# The MNIST 1 test

This is a GPU test on the MNIST dataset.

## Parameters

- Layers: Input (*784*) ⇒ Linear (*100*) ⇒ ReLU (*100*) ⇒ Linear (*100*) ⇒ ReLU (*100*) ⇒ Linear (*10*)
- Loss Function: `Mean Square Loss`
- Optimizer: `Stochastic Gradient Descent`
- Learning Rate: `0.01`
- Batch Size: `32`
- Epochs: `50`

## Results

The model achieved an accuracy of `0.81` on the test set.

![Test Results](./test_results.png)

## Loss Curve

![Accuracy and Loss over Epochs](./accuracy_loss_over_epochs.png)
