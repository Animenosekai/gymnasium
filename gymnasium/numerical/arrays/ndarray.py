class ndarray:
    """
    An array object represents a multidimensional, homogeneous array of fixed-size items.
    An associated data-type object describes the format of each element in the array (its byte-order, how many bytes it occupies in memory,
    whether it is an integer, a floating point number, or something else, etc.)
    Arrays should be constructed using array, zeros or empty (refer to the See Also section below).
    The parameters given here refer to a low-level method (ndarray(…)) for instantiating an array.
    For more information, refer to the numpy module and examine the methods and attributes of an array.
    """

    def __new__(cls, shape: tuple, dtype, buffer, offset, strides, order):
        """
        Parameters
        ----------
        cls
        shape: tuple
        dtype
        buffer
        offset
        strides
        order
        """
        pass

    def all(self, axis=None, out=None, keepdims=False, *, where=True):
        """
        Parameters
        ----------
        axis: default = None
        out: default = None
        keepdims: default = False
        where: default = True
        """
        pass

    def any(self, axis=None, out=None, keepdims=False, *, where=True):
        """
        Parameters
        ----------
        axis: default = None
        out: default = None
        keepdims: default = False
        where: default = True
        """
        pass

    def argmax(self, axis=None, out=None, *, keepdims=False):
        """
        Parameters
        ----------
        axis: default = None
        out: default = None
        keepdims: default = False
        """
        pass

    def argmin(self, axis=None, out=None, *, keepdims=False):
        """
        Parameters
        ----------
        axis: default = None
        out: default = None
        keepdims: default = False
        """
        pass

