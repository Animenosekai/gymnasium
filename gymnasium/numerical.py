import abc


class CalculusError(Exception):
    pass


class NonDifferentiable(CalculusError):
    pass


class Function(abc.ABC):
    def compute(self, *args, **kwargs) -> None:
        """
        Parameters
        ----------
        args
        kwargs
        """

    def differentiate(self, *args, **kwargs) -> None:
        """
        Parameters
        ----------
        args
        kwargs
        """


class Constant(Function):
    def __init__(self, value):
        """
        Parameters
        ----------
        value
        """
        self.value = value

    def compute(self):
        return self.value

    def differentiate(self) -> int:
        return 0


class Variable(Function):
    def compute(self, x):
        return x

    def differentiate(self) -> int:
        return 1


class Add(Function):
    def __init__(self, a, b):
        """
        Parameters
        ----------
        a
        b
        """
        self.a = a
        self.b = b

    def compute(self):
        return self.a.compute() + self.b.compute()

    def differentiate(self):
        return self.a.differentiate() + self.b.differentiate()


x = Variable()
y = Add(x, x).compute(x=1)
y = Add(x, x).differentiate(x=1)
print(y)
