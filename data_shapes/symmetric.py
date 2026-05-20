"""
SymmetricMatrix: structure-aware wrapper for symmetric matrices.
"""

from typing import Any

from .base import StructuredMatrix, _detect_backend


class SymmetricMatrix(StructuredMatrix):
    """
    Symmetric matrix wrapper.

    Parameters:

    data: ndarray or Tensor
        Square symmetric matrix.
    lower: bool
        Which triangle to use when calling routines.
    check: bool
        If True, verify symmetry.
    rtol: float
        Relative tolerance for the symmetry check.
    """

    data_shape = "symmetric"

    def __init__(
        self,
        data: Any,
        lower: bool = True,
        check: bool = True,
        rtol: float = 1e-5,
    ):
        self._lower = lower
        self._check = check
        self._rtol = rtol
        super().__init__(data)

    def _validate(self, data: Any) -> None:
        if not self._is_square(data):
            raise self._shape_error()
        if not self._check:
            return
        if self._backend == "numpy":
            import numpy as np
            if not np.allclose(data, data.T, rtol=self._rtol):
                raise ValueError("Matrix is not symmetric.")
        else:
            import torch
            if not torch.allclose(data, data.T, rtol=self._rtol):
                raise ValueError("Matrix is not symmetric.")

    def matmul(self, other: Any) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg.blas import dsymm
                result = dsymm(
                    alpha=1.0,
                    a=self._data,
                    b=other,
                    lower=int(self._lower),
                )
                return result
            except (ImportError, Exception):
                import numpy as np
                return np.matmul(self._data, other)
        else:
            import torch
            return torch.matmul(self._data, other)

    def solve(self, b: Any) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg import solve
                return solve(self._data, b, assume_a="sym")
            except ImportError:
                import numpy as np
                return np.linalg.solve(self._data, b)
        else:
            import torch
            return torch.linalg.solve(self._data, b)

    def det(self) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg import det
                return det(self._data)
            except ImportError:
                import numpy as np
                return np.linalg.det(self._data)
        else:
            import torch
            return torch.linalg.det(self._data)

    def inv(self) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg import inv
                return inv(self._data)
            except ImportError:
                import numpy as np
                return np.linalg.inv(self._data)
        else:
            import torch
            return torch.linalg.inv(self._data)

    def eig(self) -> tuple[Any, Any]:
        if self._backend == "numpy":
            try:
                from scipy.linalg import eigh
                lower = self._lower
                eigenvalues, eigenvectors = eigh(self._data, lower=lower)
                return eigenvalues, eigenvectors
            except ImportError:
                import numpy as np
                return np.linalg.eigh(self._data)
        else:
            import torch
            return torch.linalg.eigh(self._data)

    def cholesky(self) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg import cholesky
                return cholesky(self._data, lower=True)
            except ImportError:
                import numpy as np
                return np.linalg.cholesky(self._data)
        else:
            import torch
            return torch.linalg.cholesky(self._data)

    def is_positive_definite(self) -> bool:
        try:
            self.cholesky()
            return True
        except Exception:
            return False

    @classmethod
    def from_lower(cls, L: Any, **kwargs) -> "SymmetricMatrix":
        backend = _detect_backend(L)
        if backend == "numpy":
            import numpy as np
            data = L + L.T - np.diag(np.diag(L))
        else:
            import torch
            data = L + L.T - torch.diag(torch.diag(L))
        return cls(data, lower=True, check=False, **kwargs)
