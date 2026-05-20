"""
DiagonalMatrix: structure-aware wrapper for diagonal matrices.
"""

from typing import Any
from .base import StructuredMatrix


class DiagonalMatrix(StructuredMatrix):
    """
    Diagonal matrix wrapper.

    Parameters:

    data: 1D or 2D ndarray or Tensor
        Diagonal vector or a square diagonal matrix.
    check: bool
        If True, verify that off-diagonal elements are zero.
    """

    data_shape = "diagonal"

    def __init__(self, data: Any, check: bool = True):
        self._check = check
        super().__init__(data)

    def _validate(self, data: Any) -> None:
        if self._backend == "numpy":
            import numpy as np
            if data.ndim == 1:
                self._diag = data
                self._data = np.diag(data)
                return
            elif data.ndim == 2:
                if data.shape[0] != data.shape[1]:
                    raise self._shape_error()
                if self._check:
                    off = data - np.diag(np.diag(data))
                    if not np.allclose(off, 0):
                        raise ValueError("Matrix has non-zero off-diagonal elements.")
                self._diag = np.diag(data)
                self._data = data
            else:
                raise ValueError("DiagonalMatrix requires 1D or 2D input.")
        else:
            import torch
            if data.ndim == 1:
                self._diag = data
                self._data = torch.diag(data)
            elif data.ndim == 2:
                if data.shape[0] != data.shape[1]:
                    raise self._shape_error()
                if self._check:
                    off = data - torch.diag(torch.diag(data))
                    if not torch.allclose(off, torch.zeros_like(off)):
                        raise ValueError("Matrix has non-zero off-diagonal elements.")
                self._diag = torch.diag(data)
                self._data = data
            else:
                raise ValueError("DiagonalMatrix requires 1D or 2D input.")

    def matmul(self, other: Any) -> Any:
        if self._backend == "numpy":
            import numpy as np
            return self._diag[:, np.newaxis] * other
        else:
            return self._diag.unsqueeze(1) * other

    def solve(self, b: Any) -> Any:
        if self._backend == "numpy":
            import numpy as np
            if np.any(self._diag == 0):
                raise ZeroDivisionError("Diagonal contains zero entry.")
            return b / self._diag[:, np.newaxis] if b.ndim == 2 else b / self._diag
        else:
            import torch
            if torch.any(self._diag == 0):
                raise ZeroDivisionError("Diagonal contains zero entry.")
            return b / self._diag.unsqueeze(1) if b.ndim == 2 else b / self._diag

    def det(self) -> Any:
        if self._backend == "numpy":
            import numpy as np
            return np.prod(self._diag)
        else:
            import torch
            return torch.prod(self._diag)

    def inv(self) -> Any:
        if self._backend == "numpy":
            import numpy as np
            if np.any(self._diag == 0):
                raise ZeroDivisionError("Diagonal contains zero entry.")
            return DiagonalMatrix(1.0 / self._diag, check=False)
        else:
            import torch
            if torch.any(self._diag == 0):
                raise ZeroDivisionError("Diagonal contains zero entry.")
            return DiagonalMatrix(1.0 / self._diag, check=False)

    def eig(self) -> tuple[Any, Any]:
        if self._backend == "numpy":
            import numpy as np
            eigenvectors = np.eye(len(self._diag), dtype=self._data.dtype)
            return self._diag.copy(), eigenvectors
        else:
            import torch
            eigenvectors = torch.eye(len(self._diag), dtype=self._data.dtype, device=self._data.device)
            return self._diag.clone(), eigenvectors

    @property
    def diag(self) -> Any:
        return self._diag

    def scale(self, scalar: float) -> "DiagonalMatrix":
        return DiagonalMatrix(self._diag * scalar, check=False)

    def __mul__(self, scalar: float) -> "DiagonalMatrix":
        return self.scale(scalar)

    def __rmul__(self, scalar: float) -> "DiagonalMatrix":
        return self.scale(scalar)

    @classmethod
    def from_vector(cls, v: Any, **kwargs) -> "DiagonalMatrix":
        return cls(v, **kwargs)

    @classmethod
    def identity(cls, n: int, backend: str = "numpy", **np_kwargs) -> "DiagonalMatrix":
        if backend == "numpy":
            import numpy as np
            return cls(np.ones(n, **np_kwargs), check=False)
        else:
            import torch
            return cls(torch.ones(n, **np_kwargs), check=False)
