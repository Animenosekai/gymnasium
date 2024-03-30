"""
Definition of tensors, which represent a single element, a vector. Stored in memory as ndarrays.
"""
# NETS package
import nets


class Tensor(object):
    """
    A Tensor is a multi dimensional array that tracks and records previous gradients, creating a dynamic
    computational graph.
    * :attr:`data` (numpy.ndarray): numpy array of the tensor's data.
    * :attr:`requires_grad` (bool): if ``True``, will save hooks and create a computational graphs from all previous operations
        leadings to this tensor.
    * :attr:`_hooks` (nets.autograd.Hook): hook(s) leadings to this tensor. Note that this attribute should not be modified manually.
    * :attr:`grad` (float): gradient for this tensor.
    * :attr:`id` (int): id of the tensor, mainly for debug mode.

    Raises
    ------
    BackwardCallError
    """

    # Objects instance are heavy-weight in Python.
    # Setting slots free memory, and does not keep built-in functions (__builtin__ things)
    __slots__ = (
        "_data",
        "requires_grad",
        "_hooks",
        "_grad_fn",
        "_grad",
        "_id",
        "_version",
        "_device",
    )
    # A global parameter to track how many `Tensor` have been instantiate.
    # This is mainly for debugging and visualization
    _COUNTER = 0

    def __init__(self, data, requires_grad=False, device="cpu", hooks=None):
        """
        Parameters
        ----------
        data
        requires_grad: default = False
        device: default = cpu
        hooks: default = None
        """
        self.data = data
        self._data = data
        self.requires_grad = requires_grad
        self._hooks = hooks or []
        self._grad_fn = None
        self._grad = None

    @property
    def device(self):
        """"""
        return self._device.lower()

    @property
    def grad(self):
        """"""
        return self._grad

    @property
    def grad_fn(self):
        """"""
        return self._grad_fn

    @property
    def is_leaf(self):
        """"""
        if self._grad_fn is None and self._hooks == []:
            return True
        return False

    @property
    def data(self):
        """"""
        return self._data

    @data.setter
    def data(self, new_data):
        """
        Parameters
        ----------
        new_data
        """
        self._data = new_data
        # Setting the data manually means we invalidate the gradient.
        self.detach()

    @property
    def grad(self):
        """"""
        return self._grad

    @property
    def grad_fn(self):
        """"""
        return self._grad_fn

    @property
    def shape(self):
        """"""
        return self._data.shape

    @property
    def size(self):
        """"""
        return self._data.size

    @property
    def ndim(self):
        """"""
        return self._data.ndim

    @property
    def dtype(self):
        """"""
        return self._data.dtype

    @dtype.setter
    def dtype(self, new_dtype):
        """
        Parameters
        ----------
        new_dtype
        """
        self._data = self._data.astype(new_dtype)
        self.detach()

    @property
    def version(self):
        """"""
        return self._version

    @property
    def id(self):
        """"""
        return self._id

    @property
    def T(self):
        """"""
        return nets.transpose(self)

    def register_hook(self, hook):
        """
        Register a hook to a ``Tensor``
        Args:
            hook (Hook): hook to register

        Parameters
        ----------
        hook
        """
        self._hooks.append(hook)

    def astype(self, new_type):
        """
        Set a new type to the ``Tensor``'s data.
        Args:
            new_type (type): new type to convert the data

        Parameters
        ----------
        new_type
        """
        self.detach()
        return nets.astype(self, new_type)

    def detach(self):
        """
        Unlink the ``Tensor`` from the computational graph.
        By calling this method, the attribute ``_hooks`` and ``grad`` are set to their default values,
        ``None``.
        """
        self._grad = None
        self._grad_fn = None
        self._hooks = []

    def zero_grad(self):
        """
        Set to a zero ``Tensor`` the gradient. This is call when initializing a ``Tensor`` that requires gradient
        tracking, or re-initialize parameters's gradient after a training loop as they accumulate on each other.
        """
        self._grad = nets.zeros(self.shape, device=self.device, dtype="float64")
        self.detach()
        self._grad = nets.zeros(self.shape, device=self.device, dtype="float64")

    def backward(self, grad=None):
        """
        Compute a single backward pass on all ``Tensor`` linked to this one.
        The ``Tensor`` depending to this top-level ``Tensor``are stored in the ``_hooks`` attribute.
        The backward pass compute a gradient back-propagation on all ``Tensor`` registered in ``_hooks``.
        The backward pass gradient in ``grad`` attribute (and add upstream gradient if the ``Tensor``
        is used multiple times).
        .. note::
            To be able to back-propagate, the top-level ``Tensor`` must have ``requires_grad`` set to ``True``
            to propagate the gradient.
        Args:
            grad (Tensor): upstream gradient. Default is None, and will be set to ``Tensor(1.0)``, a 0-dimensional
                ``Tensor``.

        Parameters
        ----------
        grad: default = None

        Raises
        ------
        BackwardCallError
        """
        # Check if the backward pass is legit
        if not self.requires_grad:
            raise BackwardCallError(
                "called backward on non `requires_grad` tensor. Either there was no `requires_grad=True` initialization or gradients were set to `None` due to an inplace operation or the computational graph was split and gradients are no longer linked to this branch. Graph are usually split when a new tensor is created from a `numeric` function (zero, ones, eye, identity) and `requires_grad` was not specified."
            )
        if grad is None:
            if self.shape == ():
                grad = Tensor(1.0, device=self.device)
            else:
                raise RuntimeError("grad must be specified for non-0-tensor")
        # Update the gradient
        # NOTE: the gradients accumulate !
        self._grad = grad if self._grad is None else self._grad + grad
        # Back-propagation in all dependencies
        hooks = self._hooks
        if hooks is not None:
            for hook in self._hooks:
                # Compute the gradient w.r.t the operation
                backward_grad = hook.grad_fn(grad)
                # Back-propagate in the tensor used in this operation
                hook.tensor.backward(backward_grad)

    # if self._grad_fn is not None:
    #     tensors = self._grad_fn.tensors
    #     grads = self._grad_fn.backward(grad)
    #     grads = grads if isinstance(grads, tuple) else (grads,)
    #     for tensor, grad in zip(tensors, grads):
    #         if tensor.requires_grad:
    #             tensor.backward(grad)
    # TODO: handle properly nodes and leaf from different hooks
    # ?: maybe add Variable class / is_leaf attributes
    # ?: and counter to skip gradients that don't need to be set

    def to(self, device):
        """
        Change the device where the tensor is located.
        Args:
            device (str): Name of the device to save the tensor. Options are ``'cuda'`` or ``'cpu'``.

        Parameters
        ----------
        device
        """
        return Tensor(self.data, requires_grad=self.requires_grad, device=device)

    def cpu(self):
        """Move the location of the tensor to the CPU."""
        self.data = self.to("cpu").data
        self._device = "cpu"

    def cuda(self):
        """Move the location of the tensor to the GPU."""
        self.data = self.to("cuda").data
        self._device = "cuda"

    def item(self):
        """
        Get the item (float, int etc.) of a 0-dimensional ``Tensor``. It will detach the tensor from the computational
        graph by setting ``_hooks = []`` and ``grad = None`` to free memory and send this graph to the garbage collector.
        """
        self.detach()
        return self.data.item()

    def tolist(self):
        """Convert the ``Tensor`` data to a list (of list eventually)."""
        self.detach()
        return self.data.tolist()

    def numpy(self):
        """Convert the ``Tensor`` data to a ``numpy.ndarray`` object."""
        self.detach()
        return to_numpy(self.data)

    def cupy(self):
        """Convert the ``Tensor`` data to a ``numpy.ndarray`` object."""
        self.detach()
        return to_cupy(self.data)

    def sum(self, axis=None, keepdims=False):
        """
        Sum the data along a given axis. If no axis are specified, all values within the ``Tensor`` will be summed.
        Args:
            axis (int): the index of the axis to sum on.

        Parameters
        ----------
        axis: default = None
        keepdims: default = False
        """
        return nets.sum(self, axis=axis, keepdims=keepdims)

    def transpose(self, *indices):
        """
        Transpose the ``Tensor``. The operation is not in-place.
        Args:
            indices (tuple): permutation

        Parameters
        ----------
        indices
        """
        return nets.transpose(self, indices)

    def reshape(self, *shape):
        """
        Reshape a ``Tensor`` with a new shape. The transformation is not made in-place.
        .. note::
            The new shape must have the same size of the actual shape.
            If its not the case, the reshape method will raise an error.
        Args:
            *shapes int: permutation

        Parameters
        ----------
        shape
        """
        return nets.reshape(self, shape)

    def flatten(self):
        """Flatten a ``Tensor`` with a new shape. The transformation is not made in-place."""
        return nets.flatten(self)

    def append(self, t, axis=0):
        """
        Append a value(- or tensor) to a ``Tensor``.
        Args:
            t (scale, Tensor): object to add

        Parameters
        ----------
        t
        axis: default = 0
        """
        return nets.append(self, t, axis=axis)

    def __repr__(self):
        """"""
        string_data = tensor2string(
            self,
            prefix="       ",
            precision=4,
            separator=", ",
            floatmode="maxprec_equal",
            edgeitems=3,
            threshold=100,
            max_line_width=100,
        )
        requires_grad = (
            "" if not self.requires_grad else f", requires_grad={self.requires_grad}"
        )
        return f"Tensor({string_data}{requires_grad}, <{self.device.lower()}>)"

    def __len__(self):
        """"""
        return len(self.data)

    def __gt__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.gt(self, other)

    def __ge__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.ge(self, other)

    def __lt__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.lt(self, other)

    def __le__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.le(self, other)

    def __eq__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.eq(self, other)

    def __ne__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.ne(self, other)

    def __add__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.add(self, other)

    def __radd__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.add(other, self)

    def __iadd__(self, other):
        """
        Parameters
        ----------
        other
        """
        self.data = self.data + nets.to_tensor(other).data
        self._version += 1
        return self

    def __neg__(self):
        """"""
        return nets.neg(self)

    def __sub__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.sub(self, other)

    def __rsub__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.sub(other, self)

    def __isub__(self, other):
        """
        Parameters
        ----------
        other
        """
        self.data = self.data - nets.to_tensor(other).data
        self._version += 1
        return self

    def __mul__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.multiply(self, other)

    def __rmul__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.multiply(other, self)

    def __imul__(self, other):
        """
        Parameters
        ----------
        other
        """
        self.data = self.data * nets.to_tensor(other).data
        self._version += 1
        return self

    def __pow__(self, power, modulo=None):
        """
        Parameters
        ----------
        power
        modulo: default = None
        """
        return nets.pow(self, power)

    def __truediv__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.div(self, other)

    def __rtruediv__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.div(other, self)

    def __itruediv__(self, other):
        """
        Parameters
        ----------
        other
        """
        self.data = self.data / nets.to_tensor(other).data
        self._version += 1
        return self

    def __matmul__(self, other):
        """
        Parameters
        ----------
        other
        """
        return nets.dot(self, other)

    def __getitem__(self, indices):
        """
        Parameters
        ----------
        indices
        """
        return nets.slice(self, indices)

    def __setitem__(self, key, value):
        """
        Parameters
        ----------
        key
        value
        """
        return nets.set(self, key, value)

