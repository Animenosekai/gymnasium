"""Numerical utilities for calculus and function manipulation."""

import abc
import typing


class CalculusError(Exception):
    """Base class for calculus errors."""


class DifferentiationError(CalculusError):
    """Error raised when a function is not differentiable at a given point."""


class NonDifferentiableError(DifferentiationError):
    """Error raised when a function is not differentiable."""


NonDifferentiable = NonDifferentiableError


class Function(abc.ABC):
    """Abstract base class for numerical functions."""

    @abc.abstractmethod
    def compute(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """
        Compute the function value.

        Parameters
        ----------
        args : typing.Any
            Positional arguments.
        kwargs : typing.Any
            Keyword arguments.

        Returns
        -------
        typing.Any
            The computed value.

        """

    @abc.abstractmethod
    def differentiate(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """
        Differentiate the function.

        Parameters
        ----------
        args : typing.Any
            Positional arguments.
        kwargs : typing.Any
            Keyword arguments.

        Returns
        -------
        typing.Any
            The computed derivative.

        """


class Constant(Function):
    """A constant function."""

    def __init__(self, value: typing.Any) -> None:
        """Initialize the constant function."""
        self.value = value

    def compute(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """Return the constant value."""
        return self.value

    def differentiate(self, *args: typing.Any, **kwargs: typing.Any) -> int:
        """Return 0 as the derivative of a constant."""
        return 0


class Variable(Function):
    """A variable function."""

    def compute(self, x: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """Return the value of the variable."""
        return x

    def differentiate(self, *args: typing.Any, **kwargs: typing.Any) -> int:
        """Return 1 as the derivative of a variable."""
        return 1


class Add(Function):
    """Addition of two functions."""

    def __init__(self, a: Function, b: Function) -> None:
        """Initialize the addition of two functions."""
        self.a = a
        self.b = b

    def compute(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """Compute the sum of the values of the two functions."""
        return self.a.compute(*args, **kwargs) + self.b.compute(*args, **kwargs)

    def differentiate(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """Compute the sum of the derivatives of the two functions."""
        return self.a.differentiate(*args, **kwargs) + self.b.differentiate(
            *args,
            **kwargs,
        )


if __name__ == "__main__":
    x_var = Variable()
    y_val_res = Add(x_var, x_var).compute(x=1)
    y_diff_res = Add(x_var, x_var).differentiate(x=1)
