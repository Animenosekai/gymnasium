try:
    from numpy import *
except ImportError:
    import typing

    _GetItemKeys = typing.Literal[
        "C", "CONTIGUOUS", "C_CONTIGUOUS",
        "F", "FORTRAN", "F_CONTIGUOUS",
        "W", "WRITEABLE",
        "B", "BEHAVED",
        "O", "OWNDATA",
        "A", "ALIGNED",
        "X", "WRITEBACKIFCOPY",
        "CA", "CARRAY",
        "FA", "FARRAY",
        "FNC",
        "FORC",
    ]
    _SetItemKeys = typing.Literal[
        "A", "ALIGNED",
        "W", "WRITEABLE",
        "X", "WRITEBACKIFCOPY",
    ]
    
    @typing.final
    class flagsobj:
        __hash__: typing.ClassVar[None]  # type: ignore[assignment]
        aligned: bool
        # NOTE: deprecated
        # updateifcopy: bool
        writeable: bool
        writebackifcopy: bool
        @property
        def behaved(self) -> bool: ...
        @property
        def c_contiguous(self) -> bool: ...
        @property
        def carray(self) -> bool: ...
        @property
        def contiguous(self) -> bool: ...
        @property
        def f_contiguous(self) -> bool: ...
        @property
        def farray(self) -> bool: ...
        @property
        def fnc(self) -> bool: ...
        @property
        def forc(self) -> bool: ...
        @property
        def fortran(self) -> bool: ...
        @property
        def num(self) -> int: ...
        @property
        def owndata(self) -> bool: ...
        def __getitem__(self, key: _GetItemKeys) -> bool: ...
        def __setitem__(self, key: _SetItemKeys, value: bool) -> None: ...

    class _ArrayOrScalarCommon:
        @property
        def T(self):
            pass

        @property
        def data(self) -> memoryview:
            pass

        @property
        def flags(self) -> flagsobj:
            pass

        @property
        def itemsize(self) -> int:
            pass

        @property
        def nbytes(self) -> int:
            pass

        def __bool__(self) -> bool:
            pass

        def __bytes__(self) -> bytes:
            pass

        def __str__(self) -> str:
            pass

        def __repr__(self) -> str:
            pass
        
        def __copy__(self):
            pass

        def __deepcopy__(self, memo: None | dict[int, typing.Any], /):
            pass

            
        # TODO: How to deal with the non-commutative nature of `==` and `!=`?
        # xref numpy/numpy#17368
        def __eq__(self, other: Any) -> Any: ...
        def __ne__(self, other: Any) -> Any: ...
        def copy(self: _ArraySelf, order: _OrderKACF = ...) -> _ArraySelf: ...
        def dump(self, file: str | bytes | os.PathLike[str] | os.PathLike[bytes] | _SupportsWrite[bytes]) -> None: ...
        def dumps(self) -> bytes: ...
        def tobytes(self, order: _OrderKACF = ...) -> bytes: ...
        # NOTE: `tostring()` is deprecated and therefore excluded
        # def tostring(self, order=...): ...
        def tofile(
            self,
            fid: str | bytes | os.PathLike[str] | os.PathLike[bytes] | _IOProtocol,
            sep: str = ...,
            format: str = ...,
        ) -> None: ...
        # generics and 0d arrays return builtin scalars
        def tolist(self) -> Any: ...

        @property
        def __array_interface__(self) -> dict[str, Any]: ...
        @property
        def __array_priority__(self) -> float: ...
        @property
        def __array_struct__(self) -> Any: ...  # builtins.PyCapsule
        def __setstate__(self, state: tuple[
            SupportsIndex,  # version
            _ShapeLike,  # Shape
            _DType_co,  # DType
            bool,  # F-continuous
            bytes | list[Any],  # Data
        ], /) -> None: ...
        # a `bool_` is returned when `keepdims=True` and `self` is a 0d array

        @overload
        def all(
            self,
            axis: None = ...,
            out: None = ...,
            keepdims: L[False] = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> bool_: ...
        @overload
        def all(
            self,
            axis: None | _ShapeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def all(
            self,
            axis: None | _ShapeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def any(
            self,
            axis: None = ...,
            out: None = ...,
            keepdims: L[False] = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> bool_: ...
        @overload
        def any(
            self,
            axis: None | _ShapeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def any(
            self,
            axis: None | _ShapeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def argmax(
            self,
            axis: None = ...,
            out: None = ...,
            *,
            keepdims: L[False] = ...,
        ) -> intp: ...
        @overload
        def argmax(
            self,
            axis: SupportsIndex = ...,
            out: None = ...,
            *,
            keepdims: bool = ...,
        ) -> Any: ...
        @overload
        def argmax(
            self,
            axis: None | SupportsIndex = ...,
            out: _NdArraySubClass = ...,
            *,
            keepdims: bool = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def argmin(
            self,
            axis: None = ...,
            out: None = ...,
            *,
            keepdims: L[False] = ...,
        ) -> intp: ...
        @overload
        def argmin(
            self,
            axis: SupportsIndex = ...,
            out: None = ...,
            *,
            keepdims: bool = ...,
        ) -> Any: ...
        @overload
        def argmin(
            self,
            axis: None | SupportsIndex = ...,
            out: _NdArraySubClass = ...,
            *,
            keepdims: bool = ...,
        ) -> _NdArraySubClass: ...

        def argsort(
            self,
            axis: None | SupportsIndex = ...,
            kind: None | _SortKind = ...,
            order: None | str | Sequence[str] = ...,
        ) -> ndarray[Any, Any]: ...

        @overload
        def choose(
            self,
            choices: ArrayLike,
            out: None = ...,
            mode: _ModeKind = ...,
        ) -> ndarray[Any, Any]: ...
        @overload
        def choose(
            self,
            choices: ArrayLike,
            out: _NdArraySubClass = ...,
            mode: _ModeKind = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def clip(
            self,
            min: ArrayLike = ...,
            max: None | ArrayLike = ...,
            out: None = ...,
            **kwargs: Any,
        ) -> ndarray[Any, Any]: ...
        @overload
        def clip(
            self,
            min: None = ...,
            max: ArrayLike = ...,
            out: None = ...,
            **kwargs: Any,
        ) -> ndarray[Any, Any]: ...
        @overload
        def clip(
            self,
            min: ArrayLike = ...,
            max: None | ArrayLike = ...,
            out: _NdArraySubClass = ...,
            **kwargs: Any,
        ) -> _NdArraySubClass: ...
        @overload
        def clip(
            self,
            min: None = ...,
            max: ArrayLike = ...,
            out: _NdArraySubClass = ...,
            **kwargs: Any,
        ) -> _NdArraySubClass: ...

        @overload
        def compress(
            self,
            a: ArrayLike,
            axis: None | SupportsIndex = ...,
            out: None = ...,
        ) -> ndarray[Any, Any]: ...
        @overload
        def compress(
            self,
            a: ArrayLike,
            axis: None | SupportsIndex = ...,
            out: _NdArraySubClass = ...,
        ) -> _NdArraySubClass: ...

        def conj(self: _ArraySelf) -> _ArraySelf: ...

        def conjugate(self: _ArraySelf) -> _ArraySelf: ...

        @overload
        def cumprod(
            self,
            axis: None | SupportsIndex = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
        ) -> ndarray[Any, Any]: ...
        @overload
        def cumprod(
            self,
            axis: None | SupportsIndex = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def cumsum(
            self,
            axis: None | SupportsIndex = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
        ) -> ndarray[Any, Any]: ...
        @overload
        def cumsum(
            self,
            axis: None | SupportsIndex = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def max(
            self,
            axis: None | _ShapeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def max(
            self,
            axis: None | _ShapeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def mean(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def mean(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def min(
            self,
            axis: None | _ShapeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def min(
            self,
            axis: None | _ShapeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        def newbyteorder(
            self: _ArraySelf,
            __new_order: _ByteOrder = ...,
        ) -> _ArraySelf: ...

        @overload
        def prod(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def prod(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def ptp(
            self,
            axis: None | _ShapeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
        ) -> Any: ...
        @overload
        def ptp(
            self,
            axis: None | _ShapeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def round(
            self: _ArraySelf,
            decimals: SupportsIndex = ...,
            out: None = ...,
        ) -> _ArraySelf: ...
        @overload
        def round(
            self,
            decimals: SupportsIndex = ...,
            out: _NdArraySubClass = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def std(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
            ddof: float = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def std(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
            ddof: float = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def sum(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def sum(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
            keepdims: bool = ...,
            initial: _NumberLike_co = ...,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...

        @overload
        def var(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: None = ...,
            ddof: float = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> Any: ...
        @overload
        def var(
            self,
            axis: None | _ShapeLike = ...,
            dtype: DTypeLike = ...,
            out: _NdArraySubClass = ...,
            ddof: float = ...,
            keepdims: bool = ...,
            *,
            where: _ArrayLikeBool_co = ...,
        ) -> _NdArraySubClass: ...


    del typing