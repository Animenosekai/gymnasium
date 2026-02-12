# TODO

## Critical Fixes

- [x] Fix gymnasium.np wrapper to export all NumPy functions
- [x] Fix Adam optimizer iteration count (self.t)
- [x] Fix Dropout layer (mask and backward pass)
- [x] Fix L1/L2 regularization (instance vs class methods)
- [x] Fix WeightedLayer ID initialization

## API Consistency

- [x] Unify Differentiable interface (classmethod vs instance)
- [x] Fix Selu/SELU naming consistency

## Feature Completion

- [x] Implement accuracy, recall, and precision metrics
- [x] Implement model saving and loading
- [x] Implement server reporters
- [x] Implement matplotlib reporter
- [x] Implement rich reporter
- [x] Implement tqdm reporter
- [x] Implement MNIST dataset loader
- [x] Populate gymnasium.py API

## Project Identity & Cleanup

- [x] Update repository URL in gymnasium/__info__.py
- [x] Remove etiquette references in gymnasium/__main__.py
- [x] Fix typos like "macine larning"
- [x] Clean up binary artifacts and update .gitignore
- [x] Complete README.md and API docs

## Testing

- [ ] Add unit tests for layers and activations
- [ ] Create MNIST training example
