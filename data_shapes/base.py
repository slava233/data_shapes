"""
Base class for structured matrix types.
"""

from abc import ABC, abstractmethod
from typing import Any, Literal

Backend = Literal["numpy", "torch"]


def _detect_backend(data: Any) -> Backend:
    typ = type(data).__module__
    if typ.startswith("torch"):
        return "torch"
    try:
        import numpy as np
        if isinstance(data, np.ndarray):
            return "numpy"
    except ImportError:
        pass
    raise TypeError(
        f"Unsupported data type: {type(data)}."
        "Expected numpy.ndarray or torch.Tensor."
    )


class StructuredMatrix(ABC):
    """
    Abstract base class for structured matrix wrappers.

    Parameters:

    data: ndarray or Tensor
        Dense matrix data.
    data_shape: str
        Declared matrix structure.
    backend: str
        'numpy' or 'torch'.
    """

    data_shape: str = "structured"

    def __init__(self, data: Any, backend: Backend | None = None):
        self._backend: Backend = backend or _detect_backend(data)
        self._data = data
        self._validate(data)

    @abstractmethod
    def _validate(self, data: Any) -> None:
        """Validate that data conforms to the declared structure."""

    @abstractmethod
    def matmul(self, other: Any) -> Any:
        """Matrix multiplication using optimal routine."""

    @abstractmethod
    def solve(self, b: Any) -> Any:
        """Solve the linear system A @ x = b."""

    @abstractmethod
    def det(self) -> Any:
        """Compute the determinant."""

    @abstractmethod
    def inv(self) -> Any:
        """Compute the matrix inverse."""

    @abstractmethod
    def eig(self) -> tuple[Any, Any]:
        """Compute eigenvalues."""

    @property
    def data(self) -> Any:
        return self._data

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    def to_dense(self) -> Any:
        return self._data

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"shape={self.shape}, dtype={self.dtype}, backend={self.backend})"
        )

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, StructuredMatrix):
            other = other.to_dense()
        return self.matmul(other)

    def __rmatmul__(self, other: Any) -> Any:
        if self._backend == "numpy":
            import numpy as np
            return np.matmul(other, self._data)
        else:
            import torch
            return torch.matmul(other, self._data)

    def _np(self):
        import numpy as np
        return np

    def _torch(self):
        import torch
        return torch

    def _is_square(self, data: Any) -> bool:
        return len(data.shape) == 2 and data.shape[0] == data.shape[1]

    def _shape_error(self) -> ValueError:
        return ValueError(
            f"{self.__class__.__name__} requires a 2D square matrix, "
            f"got shape {tuple(self._data.shape)}."
        )
