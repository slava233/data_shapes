"""
Factory functions for creating structured matrices from plain arrays/tensors.
"""

from typing import Any

from .banded import BandedMatrix
from .diagonal import DiagonalMatrix
from .symmetric import SymmetricMatrix
from .triangular import TriangularMatrix


def as_banded(
    data: Any,
    kl: int,
    ku: int,
    band_storage: bool = False,
    check: bool = True,
) -> BandedMatrix:
    """
    Wrap an array/tensor as a BandedMatrix.

    Parameters:

    data: ndarray or Tensor
        Square banded matrix or LAPACK band-storage array.
    kl: int
        Number of sub-diagonals.
    ku: int
        Number of super-diagonals.
    band_storage: bool
        If True, `data` is already in LAPACK band-storage format.
    check: bool
        Verify that the provided dense matrix is banded.

    Returns:

    BandedMatrix
    """
    return BandedMatrix(data, kl=kl, ku=ku, band_storage=band_storage, check=check)


def as_diagonal(data: Any, check: bool = True) -> DiagonalMatrix:
    """
    Wrap a diagonal vector or a square diagonal matrix as a DiagonalMatrix.

    Parameters:

    data: 1D or 2D ndarray or Tensor
        Diagonal vector or a square diagonal matrix.
    check: bool
        Verify that off-diagonal elements are zero.

    Returns:

    DiagonalMatrix
    """
    return DiagonalMatrix(data, check=check)


def as_symmetric(data: Any, lower: bool = True, check: bool = True, rtol: float = 1e-5) -> SymmetricMatrix:
    """
    Wrap an array/tensor as a SymmetricMatrix.

    Parameters:

    data: ndarray or Tensor
        A square symmetric matrix.
    lower: bool
        Which triangle to use as source of truth. Default True.
    check: bool
        Verify symmetry on construction.
    rtol: float
        Relative tolerance for the symmetry check.

    Returns:

    SymmetricMatrix
    """
    return SymmetricMatrix(data, lower=lower, check=check, rtol=rtol)


def as_triangular(
    data: Any,
    lower: bool = False,
    unit_diagonal: bool = False,
    check: bool = True,
) -> TriangularMatrix:
    """
    Wrap an array/tensor as a TriangularMatrix.

    Parameters:

    data: ndarray or Tensor
        A square triangular matrix.
    lower: bool
        True → lower triangular. Default False (upper).
    unit_diagonal: bool
        Treat diagonal as all-ones.
    check: bool
        Verify triangularity on construction.

    Returns:

    TriangularMatrix
    """
    return TriangularMatrix(data, lower=lower, unit_diagonal=unit_diagonal, check=check)
