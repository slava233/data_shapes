"""
TriangularMatrix: structure-aware wrapper for triangular matrices.
"""

from typing import Any

from .base import StructuredMatrix


class TriangularMatrix(StructuredMatrix):
    """
    Triangular matrix wrapper.

    Parameters:

    data: ndarray or Tensor
        Square triangular matrix.
    lower: bool
        If True, lower triangular, else upper triangular.
    unit_diagonal: bool
        If True, unit triangular.
    check: bool
        If True, verify triangularity.
    """

    data_shape = "triangular"

    def __init__(
        self,
        data: Any,
        lower: bool = False,
        unit_diagonal: bool = False,
        check: bool = True,
    ):
        self._lower = lower
        self._unit_diagonal = unit_diagonal
        self._check = check
        super().__init__(data)

    def _validate(self, data: Any) -> None:
        if not self._is_square(data):
            raise self._shape_error()
        if not self._check:
            return
        if self._backend == "numpy":
            import numpy as np
            if self._lower:
                mask = np.tril(data)
                if not np.allclose(data, mask):
                    raise ValueError("Matrix is not lower-triangular.")
            else:
                mask = np.triu(data)
                if not np.allclose(data, mask):
                    raise ValueError("Matrix is not upper-triangular.")
        else:
            import torch
            if self._lower:
                if not torch.allclose(data, torch.tril(data)):
                    raise ValueError("Matrix is not lower-triangular.")
            else:
                if not torch.allclose(data, torch.triu(data)):
                    raise ValueError("Matrix is not upper-triangular.")

    def matmul(self, other: Any) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg.blas import dtrmm
                result = dtrmm(
                    alpha=1.0,
                    a=self._data,
                    b=other,
                    lower=int(self._lower),
                    trans_a=0,
                    diag=int(self._unit_diagonal),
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
                from scipy.linalg.blas import dtrsm
                result = dtrsm(
                    alpha=1.0,
                    a=self._data,
                    b=b,
                    lower=int(self._lower),
                    trans_a=0,
                    diag=int(self._unit_diagonal),
                )
                return result
            except (ImportError, Exception):
                import numpy as np
                return np.linalg.solve(self._data, b)
        else:
            import torch
            return torch.linalg.solve_triangular(
                self._data,
                b,
                upper=not self._lower,
                unitriangular=self._unit_diagonal,
            )

    def det(self) -> Any:
        if self._backend == "numpy":
            import numpy as np
            return np.prod(np.diag(self._data))
        else:
            import torch
            return torch.prod(torch.diag(self._data))

    def inv(self) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg import solve_triangular
                import numpy as np
                n = self._data.shape[0]
                I = np.eye(n, dtype=self._data.dtype)
                return solve_triangular(
                    self._data,
                    I,
                    lower=self._lower,
                    unit_diagonal=self._unit_diagonal,
                )
            except ImportError:
                import numpy as np
                return np.linalg.inv(self._data)
        else:
            import torch
            return torch.linalg.inv(self._data)

    def eig(self) -> tuple[Any, Any]:
        if self._backend == "numpy":
            import numpy as np
            eigenvalues = np.diag(self._data)
            eigenvectors = np.eye(self._data.shape[0], dtype=self._data.dtype)
            return eigenvalues, eigenvectors
        else:
            import torch
            eigenvalues = torch.diag(self._data)
            eigenvectors = torch.eye(
                self._data.shape[0],
                dtype=self._data.dtype,
                device=self._data.device,
            )
            return eigenvalues, eigenvectors

    def transpose(self) -> "TriangularMatrix":
        if self._backend == "numpy":
            return TriangularMatrix(
                self._data.T.copy(),
                lower=not self._lower,
                unit_diagonal=self._unit_diagonal,
                check=False,
            )
        else:
            return TriangularMatrix(
                self._data.T.contiguous(),
                lower=not self._lower,
                unit_diagonal=self._unit_diagonal,
                check=False,
            )

    @property
    def is_lower(self) -> bool:
        return self._lower

    @property
    def is_upper(self) -> bool:
        return not self._lower
