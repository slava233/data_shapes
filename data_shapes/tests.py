"""
Unit tests for data_shapes library.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


passed = 0
failed = 0


def test(name: str, fn):
    global passed, failed
    try:
        fn()
        print(f"  ✓  {name}")
        passed += 1
    except Exception as e:
        print(f"  ✗  {name}")
        print(f"     {type(e).__name__}: {e}")
        failed += 1


def section(title: str):
    print(f"\n── {title} {'─' * (50 - len(title))}")

# Helpers

def make_banded(n=8, kl=2, ku=2):
    A = np.zeros((n, n))
    for k in range(-kl, ku + 1):
        diag_vals = np.random.randn(n - abs(k))
        A += np.diag(diag_vals, k)
    np.fill_diagonal(A, np.abs(A).sum(axis=1) + 1)
    return A


def make_diagonal(n=5):
    return np.diag(np.random.randn(n) + 1)


def make_symmetric(n=5):
    A = np.random.randn(n, n)
    return (A + A.T) / 2


def make_spd(n=5):
    A = np.random.randn(n, n)
    return A @ A.T + n * np.eye(n)


def make_lower_triangular(n=5):
    return np.tril(np.random.randn(n, n) + np.eye(n))


def make_upper_triangular(n=5):
    return np.triu(np.random.randn(n, n) + np.eye(n))

# BandedMatrix tests

from data_shapes import as_banded, BandedMatrix

section("BandedMatrix — NumPy")

def _band_construction():
    A = make_banded(n=8, kl=2, ku=2)
    m = as_banded(A, kl=2, ku=2)
    assert m.data_shape == "banded"
    assert m.kl == 2
    assert m.ku == 2
    assert m.shape == (8, 8)

def _band_bandwidth():
    A = make_banded(n=8, kl=2, ku=3)
    m = as_banded(A, kl=2, ku=3, check=False)
    assert m.bandwidth == 6

def _band_dense_roundtrip():
    A = make_banded(n=6, kl=1, ku=1)
    m = as_banded(A, kl=1, ku=1)
    reconstructed = m.to_dense()
    assert np.allclose(reconstructed, A, atol=1e-10)

def _band_solve():
    A = make_banded(n=8, kl=2, ku=2)
    b = np.random.randn(8)
    m = as_banded(A, kl=2, ku=2)
    x = m.solve(b)
    assert np.allclose(A @ x, b, atol=1e-8)

def _band_memory_ratio():
    n = 100
    A = make_banded(n=n, kl=3, ku=3)
    m = as_banded(A, kl=3, ku=3, check=False)
    ratio = m.memory_ratio()
    assert ratio < 1.0, "Band storage should use less memory than dense"
    assert ratio == (3 + 3 + 1) * n / (n * n)

def _band_matmul_vector():
    A = make_banded(n=8, kl=1, ku=1)
    b = np.random.randn(8)
    m = as_banded(A, kl=1, ku=1)
    result = m.matmul(b)
    assert np.allclose(result, A @ b, atol=1e-8)

def _band_det():
    A = make_banded(n=5, kl=1, ku=1)
    m = as_banded(A, kl=1, ku=1)
    assert np.isclose(m.det(), np.linalg.det(A), rtol=1e-8)

test("Construction and metadata", _band_construction)
test("bandwidth property", _band_bandwidth)
test("Dense round-trip", _band_dense_roundtrip)
test("solve() correctness", _band_solve)
test("memory_ratio() < 1", _band_memory_ratio)
test("matmul(vector) correctness", _band_matmul_vector)
test("det() correctness", _band_det)

# DiagonalMatrix tests

from data_shapes import as_diagonal, DiagonalMatrix

section("DiagonalMatrix — NumPy")

def _diag_from_vector():
    d = np.array([1.0, 2.0, 3.0])
    m = as_diagonal(d)
    assert m.data_shape == "diagonal"
    assert m.shape == (3, 3)
    assert np.allclose(m.diag, d)

def _diag_from_matrix():
    D = make_diagonal()
    m = as_diagonal(D)
    assert m.shape == (5, 5)
    assert np.allclose(m.diag, np.diag(D))

def _diag_rejects_non_diagonal():
    A = np.array([[1, 2], [0, 4]], dtype=float)
    try:
        as_diagonal(A)
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass

def _diag_matmul():
    d = np.array([2.0, 3.0, 4.0])
    B = np.random.randn(3, 3)
    m = as_diagonal(d)
    result = m.matmul(B)
    assert np.allclose(result, np.diag(d) @ B, atol=1e-10)

def _diag_solve():
    d = np.array([1.0, 2.0, 4.0])
    b = np.array([2.0, 6.0, 8.0])
    m = as_diagonal(d)
    x = m.solve(b)
    assert np.allclose(x, b / d, atol=1e-10)

def _diag_det():
    d = np.array([2.0, 3.0, 5.0])
    m = as_diagonal(d)
    assert np.isclose(m.det(), 30.0)

def _diag_inv():
    d = np.array([2.0, 4.0, 8.0])
    m = as_diagonal(d)
    inv_m = m.inv()
    assert np.allclose(inv_m.diag, 1.0 / d)

def _diag_eig():
    d = np.array([3.0, 1.0, 2.0])
    m = as_diagonal(d)
    vals, vecs = m.eig()
    assert np.allclose(np.sort(vals), np.sort(d))
    assert np.allclose(vecs, np.eye(3))

def _diag_scale():
    d = np.array([1.0, 2.0, 3.0])
    m = as_diagonal(d)
    scaled = m.scale(2.0)
    assert np.allclose(scaled.diag, d * 2)

def _diag_identity():
    I = DiagonalMatrix.identity(4)
    assert np.allclose(I.diag, np.ones(4))

def _diag_memory_efficient():
    n = 1000
    d = np.ones(n)
    m = as_diagonal(d)
    assert len(m.diag) == n

test("Construct from 1-D vector", _diag_from_vector)
test("Construct from 2-D matrix", _diag_from_matrix)
test("Rejects non-diagonal input", _diag_rejects_non_diagonal)
test("matmul() correctness", _diag_matmul)
test("solve() correctness", _diag_solve)
test("det() == product of diag", _diag_det)
test("inv() correctness", _diag_inv)
test("eig() returns diagonal entries", _diag_eig)
test("scale()", _diag_scale)
test("identity() constructor", _diag_identity)
test("Compact O(n) storage", _diag_memory_efficient)

# SymmetricMatrix tests

from data_shapes import as_symmetric, SymmetricMatrix

section("SymmetricMatrix — NumPy")

def _sym_construction():
    S = make_symmetric()
    m = as_symmetric(S)
    assert m.data_shape == "symmetric"
    assert m.shape == (5, 5)
    assert m.backend == "numpy"

def _sym_rejects_non_symmetric():
    A = np.array([[1, 2], [3, 4]], dtype=float)
    try:
        as_symmetric(A)
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass

def _sym_eig_real():
    S = make_symmetric()
    m = as_symmetric(S)
    vals, vecs = m.eig()
    assert np.isrealobj(vals), "Symmetric eigenvalues should be real"
    assert vecs.shape == (5, 5)

def _sym_solve():
    S = make_spd()
    b = np.random.randn(5)
    m = as_symmetric(S, check=False)
    x = m.solve(b)
    assert np.allclose(S @ x, b, atol=1e-8)

def _sym_cholesky():
    S = make_spd()
    m = as_symmetric(S, check=False)
    L = m.cholesky()
    assert np.allclose(L @ L.T, S, atol=1e-8)

def _sym_is_positive_definite():
    S = make_spd()
    m = as_symmetric(S, check=False)
    assert m.is_positive_definite()

def _sym_matmul():
    S = make_symmetric()
    B = np.random.randn(5, 3)
    m = as_symmetric(S, check=False)
    result = m @ B
    assert np.allclose(result, S @ B, atol=1e-8)

def _sym_from_lower():
    L = np.tril(np.random.randn(5, 5))
    m = SymmetricMatrix.from_lower(L)
    assert m.data_shape == "symmetric"

test("Construction and metadata", _sym_construction)
test("Rejects non-symmetric input", _sym_rejects_non_symmetric)
test("Eigenvalues are real", _sym_eig_real)
test("solve() correctness", _sym_solve)
test("cholesky() correctness", _sym_cholesky)
test("is_positive_definite()", _sym_is_positive_definite)
test("matmul() correctness", _sym_matmul)
test("from_lower() constructor", _sym_from_lower)

# TriangularMatrix tests

from data_shapes import as_triangular, TriangularMatrix

section("TriangularMatrix — NumPy")

def _tri_upper_construction():
    T = make_upper_triangular()
    m = as_triangular(T, lower=False)
    assert m.data_shape == "triangular"
    assert m.is_upper

def _tri_lower_construction():
    T = make_lower_triangular()
    m = as_triangular(T, lower=True)
    assert m.is_lower

def _tri_rejects_non_triangular():
    A = np.array([[1, 2], [3, 4]], dtype=float)
    try:
        as_triangular(A, lower=False)
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass

def _tri_solve_upper():
    T = make_upper_triangular()
    b = np.random.randn(5)
    m = as_triangular(T, lower=False)
    x = m.solve(b)
    assert np.allclose(T @ x, b, atol=1e-8)

def _tri_solve_lower():
    T = make_lower_triangular()
    b = np.random.randn(5)
    m = as_triangular(T, lower=True)
    x = m.solve(b)
    assert np.allclose(T @ x, b, atol=1e-8)

def _tri_det_fast():
    T = make_upper_triangular()
    m = as_triangular(T, lower=False)
    assert np.isclose(m.det(), np.linalg.det(T), rtol=1e-8)

def _tri_eig_from_diagonal():
    T = make_upper_triangular()
    m = as_triangular(T, lower=False)
    vals, _ = m.eig()
    expected = np.sort(np.diag(T))
    assert np.allclose(np.sort(vals.real), expected, rtol=1e-8)

def _tri_inv():
    T = make_upper_triangular()
    m = as_triangular(T, lower=False)
    T_inv = m.inv()
    assert np.allclose(T @ T_inv, np.eye(5), atol=1e-8)

def _tri_transpose_flips():
    T = make_upper_triangular()
    m = as_triangular(T, lower=False)
    mt = m.transpose()
    assert mt.is_lower

test("Upper triangular construction", _tri_upper_construction)
test("Lower triangular construction", _tri_lower_construction)
test("Rejects non-triangular input", _tri_rejects_non_triangular)
test("Upper triangular solve()", _tri_solve_upper)
test("Lower triangular solve()", _tri_solve_lower)
test("det() == np.linalg.det()", _tri_det_fast)
test("eig() returns diagonal entries", _tri_eig_from_diagonal)
test("inv() correctness", _tri_inv)
test("transpose() flips orientation", _tri_transpose_flips)

# PyTorch tests

section("PyTorch backend")

try:
    import torch

    def _torch_symmetric():
        A = torch.randn(5, 5)
        S = (A + A.T) / 2
        m = as_symmetric(S, check=False)
        assert m.backend == "torch"
        vals, vecs = m.eig()
        assert vals.is_floating_point()

    def _torch_triangular_solve():
        T = torch.triu(torch.randn(5, 5) + torch.eye(5))
        b = torch.randn(5, 1)
        m = as_triangular(T, lower=False, check=False)
        x = m.solve(b)
        assert torch.allclose(T @ x, b, atol=1e-5)

    def _torch_diagonal_matmul():
        d = torch.tensor([1.0, 2.0, 3.0])
        B = torch.randn(3, 4)
        m = as_diagonal(d)
        assert m.backend == "torch"
        result = m.matmul(B)
        expected = torch.diag(d) @ B
        assert torch.allclose(result, expected, atol=1e-8)

    def _torch_banded_solve():
        n = 6
        A_np = make_banded(n=n, kl=1, ku=1)
        A = torch.tensor(A_np, dtype=torch.float64)
        b = torch.randn(n, dtype=torch.float64)
        m = as_banded(A, kl=1, ku=1)
        x = m.solve(b)
        assert torch.allclose(A @ x, b, atol=1e-6)

    test("Symmetric eigh on Tensor", _torch_symmetric)
    test("Triangular solve on Tensor", _torch_triangular_solve)
    test("Diagonal matmul on Tensor", _torch_diagonal_matmul)
    test("Banded solve on Tensor", _torch_banded_solve)

except ImportError:
    print("  [PyTorch not installed — skipping torch tests]")

# Miscellaneous

section("Common interface")

def _repr_works():
    S = make_symmetric()
    m = as_symmetric(S, check=False)
    r = repr(m)
    assert "SymmetricMatrix" in r

def _to_dense():
    d = np.ones(4)
    m = as_diagonal(d)
    dense = m.to_dense()
    assert dense.shape == (4, 4)
    assert np.allclose(np.diag(dense), d)

def _matmul_operator():
    S = make_symmetric()
    B = np.random.randn(5, 3)
    m = as_symmetric(S, check=False)
    result = m @ B
    assert result.shape == (5, 3)

test("__repr__()", _repr_works)
test("to_dense()", _to_dense)
test("@ operator dispatches to matmul()", _matmul_operator)

# Summary

print(f"\n{'═' * 55}")
print(f"  Results:  {passed} passed  |  {failed} failed  |  {passed+failed} total")
print(f"{'═' * 55}\n")

if failed:
    sys.exit(1)
