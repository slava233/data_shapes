"""
Structured matrix interface for NumPy and PyTorch.

Provides structure-aware matrix types that automatically dispatch
to optimized BLAS/LAPACK routines

Supported matricx types:
    - BandedMatrix
    - DiagonalMatrix
    - SymmetricMatrix
    - TriangularMatrix

Supported backends:
    - NumPy
    - PyTorch
"""

from .base import StructuredMatrix
from .banded import BandedMatrix
from .diagonal import DiagonalMatrix
from .symmetric import SymmetricMatrix
from .triangular import TriangularMatrix
from .factory import as_symmetric, as_triangular, as_diagonal, as_banded

__all__ = [
    "StructuredMatrix",
    "BandedMatrix",
    "DiagonalMatrix",
    "SymmetricMatrix",
    "TriangularMatrix",
    "as_banded",
    "as_diagonal",
    "as_symmetric",
    "as_triangular",
]
