"""
The set module
This module contains the Set class which is used to store data for training and testing.
"""

import dataclasses
import typing

from gymnasium import np
from gymnasium import typed as t


@dataclasses.dataclass
class Set:
    inputs: t.Tensor
    "The inputting data"
    expected: t.Tensor
    "The expected data"
    permutation: t.Array1D = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """
        After the set is initialized

        Raises
        ------
        ValueError
        """
        self.validate()
        self.permutation = np.arange(self.inputs.shape[0])

    def validate(self) -> None:
        """
        Validate the set

        Raises
        ------
        ValueError
        """
        self.inputs = np.atleast_2d(self.inputs)
        self.expected = np.atleast_2d(self.expected)
        if self.inputs.shape[0] != self.expected.shape[0]:
            raise ValueError(
                "The number of inputs must equal the number of expected values.",
            )

    def reorder(self, permutation: t.Array1D) -> None:
        """
        Reorder the data

        Parameters
        ----------
        permutation: np.ndarray
            The permutation to reorder the data with
        """
        # We need to use the original data to reorder correctly
        # or we keep track of the cumulative permutation.
        # Here we assume we reorder from the current state.
        self.inputs = self.inputs[permutation]
        self.expected = self.expected[permutation]
        self.permutation = self.permutation[permutation]

    def shuffle(self) -> None:
        """Shuffles the data"""
        # It is assumed that `self.inputs.shape[0] == self.expected.shape[0]`
        self.reorder(np.random.permutation(self.inputs.shape[0]))

    def original(self) -> None:
        """Reverts the set to its original state"""
        self.reorder(self.invert_permutation)

    @property
    def original_inputs(self) -> t.Tensor:
        """The original inputs"""
        return self.inputs[self.invert_permutation]

    @property
    def original_expected(self) -> t.Tensor:
        """The original expected values"""
        return self.expected[self.invert_permutation]

    @property
    def invert_permutation(self) -> t.Array1D:
        """The inverted permutation"""
        return np.argsort(self.permutation)

    @typing.overload
    def partition(
        self,
        training: float,
        validation: float,
        test: float,
    ) -> list["Set"]: ...

    @typing.overload
    def partition(self, training: float, validation: float) -> list["Set"]: ...

    @typing.overload
    def partition(self, *ratios: float, **kwargs: float) -> list["Set"]: ...

    def partition(self, *ratios: float, **kwargs: float) -> list["Set"]:
        """
        Partition the set into multiple sets.

        Parameters
        ----------
        ratios: float, optional
            The ratios of the partitions.
            By default, the training set is 80% of the data and the testing set is 20% of the data.
        kwargs

        Raises
        ------
        ValueError
        """
        all_ratios = list(ratios) + list(kwargs.values())
        if not all_ratios:
            all_ratios = [0.8, 0.2]
        if abs(sum(all_ratios) - 1.0) > 1e-9:
            raise ValueError("The sum of the ratios must be 1.")

        sizes = [int(ratio * self.inputs.shape[0]) for ratio in all_ratios]
        # Adjust last size to account for rounding errors
        sizes[-1] = self.inputs.shape[0] - sum(sizes[:-1])

        results = []
        current = 0
        for size in sizes:
            results.append(
                Set(
                    self.inputs[current : current + size],
                    self.expected[current : current + size],
                ),
            )
            current += size
        return results

    def batches(self, batch_size: int) -> typing.Iterator["Set"]:
        """
        Iterate over the set in batches.

        Parameters
        ----------
        batch_size: int
            The size of each batch.

        Returns
        -------
        list
        """
        for i in range(0, len(self), batch_size):
            yield Set(
                self.inputs[i : i + batch_size],
                self.expected[i : i + batch_size],
            )

    def __iter__(self) -> typing.Iterator[tuple[t.Tensor, t.Tensor]]:
        """Iterate over the set"""
        for i in range(len(self)):
            yield (self.inputs[i], self.expected[i])

    def __len__(self) -> int:
        """The length of the set"""
        return self.inputs.shape[0]

    def __getitem__(self, index: int | slice | t.Array1D) -> "Set":
        """
        Get an item from the set

        Parameters
        ----------
        index
        """
        return Set(inputs=self.inputs[index], expected=self.expected[index])

    def __setitem__(self, index: typing.Any, value: tuple[t.Tensor, t.Tensor]) -> None:
        """
        Set an item in the set

        Parameters
        ----------
        index
        value
        """
        self.inputs[index], self.expected[index] = value

    def __repr__(self) -> str:
        """The representation of the set"""
        return f"Set({len(self)} elements)"

    @classmethod
    def empty(cls) -> "Set":
        """
        An empty set

        Parameters
        ----------
        cls
        """
        return cls(np.empty((0, 0)), np.empty((0, 0)))
