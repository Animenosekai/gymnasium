# Activations

This directory contains the implementations of the activation functions used in the neural network.

## Index

- [Index](#index)
- [List of activation functions](#list-of-activation-functions)
  - [`ArcTangent`](#arctangent)
    - [Expression](#expression)
    - [Derivative](#derivative)
    - [Aliases](#aliases)
  - [`BentIdentity`](#bentidentity)
  - [`BinaryStep`](#binarystep)
  - [`ELU`](#elu)
  - [`GELU`](#gelu)
  - [`HyperbolicTangent`](#hyperbolictangent)
  - [`Identity`](#identity)
  - [`Linear`](#linear)
  - [`MaxOut`](#maxout)
  - [`RadialBasis`](#radialbasis)
  - [`ReLU`](#relu)
  - [`Serf`](#serf)
  - [`Sigmoid`](#sigmoid)
  - [`SoftPlus`](#softplus)
  - [`SoftSign`](#softsign)


## List of activation functions

### [`ArcTangent`](./arc_tangent.py)

An activation function that is the inverse of the tangent function.

#### Expression

$$
f(x) = \tan^{-1}(x) = \arctan(x)
$$

#### Derivative

$$
f'(x) = \frac{1}{1 + x^2}
$$

#### Aliases

- `ArcTan`
- `Atan`
- `atan`

### [`BentIdentity`](./bent_identity.py)

### [`BinaryStep`](./binary_step.py)

### [`ELU`](./elu.py)

### [`GELU`](./gelu.py)

### [`HyperbolicTangent`](./hyperbolic_tangent.py)

### [`Identity`](./identity.py)

### [`Linear`](./linear.py)

### [`MaxOut`](./maxout.py)

### [`RadialBasis`](./radial_basis.py)

### [`ReLU`](./relu.py)

### [`Serf`](./serf.py)

### [`Sigmoid`](./sigmoid.py)

### [`SoftPlus`](./soft_plus.py)

### [`SoftSign`](./soft_sign.py)
