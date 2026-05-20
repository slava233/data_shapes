"""
BandedMatrix: structure-aware wrapper for banded matrices.
"""

from typing import Any
from .base import StructuredMatrix


class BandedMatrix(StructuredMatrix):
    """
    Banded matrix wrapper.

    Parameters:

    data: 1D or 2D ndarray or Tensor
        Square banded matrix or LAPACK band-storage array.
    kl: int
        Number of sub-diagonals.
    ku: int
        Number of super-diagonals.
    band_storage: bool
        If True, `data` is already in LAPACK band-storage format.
    check: bool
        If True, verify that the provided dense matrix is banded.
    """

    data_shape = "banded"

    def __init__(
        self,
        data: Any,
        kl: int,
        ku: int,
        band_storage: bool = False,
        check: bool = True,
    ):
        if kl < 0 or ku < 0:
            raise ValueError("kl and ku must be non-negative integers.")
        self._kl = kl
        self._ku = ku
        self._band_storage = band_storage
        self._check = check
        super().__init__(data)

    def _validate(self, data: Any) -> None:
        if self._band_storage:
            self._n = data.shape[1]
            self._ab = data
            self._data = self._band_to_dense(data)
        else:
            if not self._is_square(data):
                raise self._shape_error()
            self._n = data.shape[0]
            if self._check:
                self._verify_band(data)
            self._ab = self._dense_to_band(data)
            self._data = data

    def _verify_band(self, data: Any) -> None:
        if self._backend == "numpy":
            import numpy as np
            n = data.shape[0]
            for i in range(n):
                for j in range(n):
                    if (abs(i - j) > self._kl and i > j) or (abs(i - j) > self._ku and j > i):
                        if not np.isclose(data[i, j], 0):
                            raise ValueError(
                                f"Element ({i},{j}) is outside the band "
                                f"(kl={self._kl}, ku={self._ku}) but non-zero."
                            )
        else:
            import torch
            n = data.shape[0]
            for i in range(n):
                for j in range(n):
                    if (abs(i - j) > self._kl and i > j) or (abs(i - j) > self._ku and j > i):
                        if not torch.isclose(data[i, j], torch.tensor(0.0, dtype=data.dtype)):
                            raise ValueError(
                                f"Element ({i},{j}) is outside the band "
                                f"(kl={self._kl}, ku={self._ku}) but non-zero."
                            )

    def _dense_to_band(self, data: Any) -> Any:
        n = data.shape[0]
        kl, ku = self._kl, self._ku
        rows = kl + ku + 1
        if self._backend == "numpy":
            import numpy as np
            ab = np.zeros((rows, n), dtype=data.dtype)
            for j in range(n):
                for i in range(max(0, j - ku), min(n, j + kl + 1)):
                    ab[ku + i - j, j] = data[i, j]
            return ab
        else:
            import torch
            ab = torch.zeros((rows, n), dtype=data.dtype, device=data.device)
            for j in range(n):
                for i in range(max(0, j - ku), min(n, j + kl + 1)):
                    ab[ku + i - j, j] = data[i, j]
            return ab

    def _band_to_dense(self, ab: Any) -> Any:
        n = ab.shape[1]
        kl, ku = self._kl, self._ku
        if self._backend == "numpy":
            import numpy as np
            dense = np.zeros((n, n), dtype=ab.dtype)
            for j in range(n):
                for i in range(max(0, j - ku), min(n, j + kl + 1)):
                    dense[i, j] = ab[ku + i - j, j]
            return dense
        else:
            import torch
            dense = torch.zeros((n, n), dtype=ab.dtype, device=ab.device)
            for j in range(n):
                for i in range(max(0, j - ku), min(n, j + kl + 1)):
                    dense[i, j] = ab[ku + i - j, j]
            return dense

    def matmul(self, other: Any) -> Any:
        if self._backend == "numpy":
            import numpy as np
            if other.ndim == 1:
                try:
                    from scipy.linalg.blas import dgbmv
                    result = dgbmv(
                        m=self._n,
                        n=self._n,
                        kl=self._kl,
                        ku=self._ku,
                        alpha=1.0,
                        a=self._ab,
                        x=other,
                    )
                    return result
                except (ImportError, Exception):
                    return np.matmul(self._data, other)
            else:
                return np.matmul(self._data, other)
        else:
            import torch
            return torch.matmul(self._data, other)

    def solve(self, b: Any) -> Any:
        if self._backend == "numpy":
            try:
                from scipy.linalg import solve_banded
                return solve_banded((self._kl, self._ku), self._ab, b)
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
                from scipy.linalg import eig
                return eig(self._data)
            except ImportError:
                import numpy as np
                return np.linalg.eig(self._data)
        else:
            import torch
            return torch.linalg.eig(self._data)

    @property
    def kl(self) -> int:
        return self._kl

    @property
    def ku(self) -> int:
        return self._ku

    @property
    def band_data(self) -> Any:
        return self._ab

    @property
    def bandwidth(self) -> int:
        return self._kl + self._ku + 1

    def memory_ratio(self) -> float:
        n = self._n
        band_elements = (self._kl + self._ku + 1) * n
        dense_elements = n * n
        return band_elements / dense_elements
