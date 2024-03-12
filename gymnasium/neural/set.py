"""
The set module
This module contains the Set class which is used to store data for training and testing.
"""
import dataclasses
import typing

import numpy as np
import numpy.typing as npt


@dataclasses.dataclass
class Set:
    inputs: npt.NDArray[np.number]
    "The inputting data"
    expected: npt.NDArray[np.number]
    "The expected data"

    def __post_init__(self):
        """
        After the set is initialized

        Raises
        ------
        ValueError
        """
        self.validate()
        self.permutation = np.arange(self.inputs.shape[0])

    def validate(self):
        """
        Validate the set

        Raises
        ------
        ValueError
        """
        if not isinstance(self.inputs, np.ndarray):
            self.inputs = np.array(self.inputs)
        if not isinstance(self.expected, np.ndarray):
            self.expected = np.array(self.expected)
        if self.inputs.shape[0] != self.expected.shape[0]:
            raise ValueError(
                "The number of inputs must equal the number of expected values."
            )

    def reorder(self, permutation: np.ndarray):
        """
        Reorder the data

        Parameters
        ----------
        permutation: np.ndarray
            The permutation to reorder the data with
        """
        self.inputs = self.original_inputs[permutation]
        self.expected = self.original_expected[permutation]
        self.permutation = permutation

    def shuffle(self):
        """Shuffles the data"""
        # It is assumed that `self.inputs.shape[0] == self.expected.shape[0]`
        self.reorder(np.random.permutation(self.inputs.shape[0]))

    def original(self):
        """Reverts the set to its original state"""
        self.reorder(self.invert_permutation)

    @property
    def original_inputs(self):
        """The original inputs"""
        return self.inputs[self.invert_permutation]

    @property
    def original_expected(self):
        """The original expected values"""
        return self.expected[self.invert_permutation]

    @property
    def invert_permutation(self):
        """The inverted permutation"""
        return np.argsort(self.permutation)

    @typing.overload
    def partition(self, training: float, validation: float, test: float) -> list["Set"]:
        """
        Parameters
        ----------
        training: float
        validation: float
        test: float

        Returns
        -------
        list
        """
        ...

    @typing.overload
    def partition(self, training: float, validation: float) -> list["Set"]:
        """
        Parameters
        ----------
        training: float
        validation: float

        Returns
        -------
        list
        """
        ...

    @typing.overload
    def partition(self, *ratios: float, **kwargs) -> list["Set"]:
        """
        Parameters
        ----------
        ratios
        kwargs

        Returns
        -------
        list
        """
        ...

    def partition(self, *ratios: float, **kwargs):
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
        ratios = (*ratios, *kwargs.values())
        if not ratios:
            ratios = (0.8, 0.2)
        if sum(ratios) != 1:
            raise ValueError("The sum of the ratios must be 1.")
        sizes = [int(ratio * self.inputs.shape[0]) for ratio in ratios]
        return [
            Set(
                self.inputs[sum(sizes[:i]) : sum(sizes[: i + 1])],
                self.expected[sum(sizes[:i]) : sum(sizes[: i + 1])],
            )
            for i, _ in enumerate(sizes)
        ]

    def batches(self, batch_size: int):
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
                self.inputs[i : i + batch_size], self.expected[i : i + batch_size]
            )

    def __iter__(self):
        """Iterate over the set"""
        for i in self.permutation:
            yield (self.inputs[i], self.expected[i])

    def __len__(self):
        """The length of the set"""
        return self.inputs.shape[0]

    def __getitem__(self, index):
        """
        Get an item from the set

        Parameters
        ----------
        index
        """
        return Set(inputs=self.inputs[index], expected=self.expected[index])

    def __setitem__(self, index, value):
        """
        Set an item in the set

        Parameters
        ----------
        index
        value
        """
        self.inputs[index], self.expected[index] = value

    def __repr__(self):
        """The representation of the set"""
        return f"Set({len(self)} elements)"

    @classmethod
    def empty(cls):
        """
        An empty set

        Parameters
        ----------
        cls
        """
        return cls(np.empty(0), np.empty(0))

