"""
Performance comparison: data_shapes vs vanilla NumPy/PyTorch.

Measures execution time and memory savings for each structured matrix type
across a range of matrix sizes.

Usage:
    python benchmark.py
    python benchmark.py --sizes 100 500 1000 --torch
"""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from data_shapes import (
    as_symmetric, as_triangular, as_diagonal, as_banded
)

# Helpers

def timer(fn, repeats: int = 100) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def hdr(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")
    print(f"{'Size':>8}  {'Vanilla (s)':>12}  {'Structured (s)':>15}  {'Speedup':>8}  {'Note'}")
    print(f"{'─' * 8}  {'─' * 12}  {'─' * 15}  {'─' * 8}  {'─' * 20}")


def row(n, vanilla_t, struct_t, note=""):
    speedup = vanilla_t / struct_t if struct_t > 0 else float("inf")
    mark = "✓" if speedup >= 1.0 else "~"
    print(f"{n:>8}  {vanilla_t:>12.6f}  {struct_t:>15.6f}  {speedup:>7.2f}x  {mark} {note}")

# Benchmarks

def bench_symmetric(sizes):
    hdr("Symmetric — eigh vs eig  (eigendecomposition)")
    for n in sizes:
        A = np.random.randn(n, n)
        S = (A + A.T) / 2
        b = np.random.randn(n)

        sym = as_symmetric(S, check=False)

        vanilla_t = timer(lambda: np.linalg.eig(S))
        struct_t  = timer(lambda: sym.eig())
        row(n, vanilla_t, struct_t, "eigh vs eig")

    hdr("Symmetric — solve  (assume_a='sym' vs linalg.solve)")
    for n in sizes:
        A = np.random.randn(n, n)
        S = A @ A.T + n * np.eye(n)
        b = np.random.randn(n)
        sym = as_symmetric(S, check=False)

        vanilla_t = timer(lambda: np.linalg.solve(S, b))
        struct_t  = timer(lambda: sym.solve(b))
        row(n, vanilla_t, struct_t, "sym solve vs linalg.solve")


def bench_triangular(sizes):
    hdr("Triangular — triangular solve vs linalg.solve")
    for n in sizes:
        T = np.triu(np.random.randn(n, n))
        b = np.random.randn(n)
        tri = as_triangular(T, lower=False, check=False)

        vanilla_t = timer(lambda: np.linalg.solve(T, b))
        struct_t  = timer(lambda: tri.solve(b))
        row(n, vanilla_t, struct_t, "dtrsm vs linalg.solve")

    hdr("Triangular — determinant  (O(n) product vs O(n³) LU)")
    for n in sizes:
        T = np.triu(np.random.randn(n, n))
        tri = as_triangular(T, lower=False, check=False)

        vanilla_t = timer(lambda: np.linalg.det(T))
        struct_t  = timer(lambda: tri.det())
        row(n, vanilla_t, struct_t, "diag product vs LU det")


def bench_diagonal(sizes):
    hdr("Diagonal — matmul  (O(n²) broadcast vs O(n³) GEMM)")
    for n in sizes:
        d = np.random.randn(n)
        B = np.random.randn(n, n)
        diag = as_diagonal(d, check=False)

        vanilla_t = timer(lambda: np.diag(d) @ B)
        struct_t  = timer(lambda: diag.matmul(B))
        row(n, vanilla_t, struct_t, "broadcast vs GEMM")

    hdr("Diagonal — memory savings")
    for n in sizes:
        dense_bytes  = n * n * 8
        struct_bytes = n * 8
        ratio = struct_bytes / dense_bytes
        print(f"{n:>8}  dense={dense_bytes/1e6:>7.2f} MB  "
              f"diag={struct_bytes/1e3:>7.2f} KB  "
              f"ratio={ratio:.4f}  ({(1-ratio)*100:.1f}% savings)")


def bench_banded(sizes, kl=3, ku=3):
    hdr(f"Banded (kl={kl}, ku={ku}) — solve  (solve_banded vs linalg.solve)")
    for n in sizes:
        A = np.zeros((n, n))
        for k in range(-kl, ku + 1):
            diag_vals = np.random.randn(n - abs(k))
            A += np.diag(diag_vals, k)
        np.fill_diagonal(A, np.abs(A).sum(axis=1) + 1)

        b = np.random.randn(n)
        band = as_banded(A, kl=kl, ku=ku, check=False)

        vanilla_t = timer(lambda: np.linalg.solve(A, b))
        struct_t  = timer(lambda: band.solve(b))
        row(n, vanilla_t, struct_t, "solve_banded vs linalg.solve")

    hdr(f"Banded (kl={kl}, ku={ku}) — memory ratio")
    for n in sizes:
        band = as_banded(np.eye(n), kl=kl, ku=ku, check=False)
        ratio = band.memory_ratio()
        print(f"{n:>8}  band storage = {ratio:.4f} of dense  "
              f"({(1-ratio)*100:.1f}% savings)")


def main():
    parser = argparse.ArgumentParser(description="data_shapes benchmark")
    parser.add_argument(
        "--sizes", nargs="+", type=int,
        default=[100, 500, 1000],
        help="Matrix sizes to benchmark"
    )
    parser.add_argument("--torch", action="store_true", help="Also run PyTorch benchmarks")
    args = parser.parse_args()

    sizes = args.sizes
    print(f"\n{'=' * 60}")
    print("  data_shapes  —  NumPy Structured Matrix Benchmark")
    print(f"  Matrix sizes: {sizes}")
    print(f"{'=' * 60}")

    bench_symmetric(sizes)
    bench_triangular(sizes)
    bench_diagonal(sizes)
    bench_banded(sizes)

    if args.torch:
        bench_torch(sizes)

    print(f"\n{'=' * 60}")
    print("  Benchmark complete.")
    print(f"{'=' * 60}\n")


def bench_torch(sizes):
    try:
        import torch
    except ImportError:
        print("\n[PyTorch not installed — skipping torch benchmarks]")
        return

    from data_shapes import as_symmetric, as_triangular

    hdr("PyTorch — Symmetric eigh vs eig")
    for n in sizes:
        A = torch.randn(n, n)
        S = (A + A.T) / 2
        sym = as_symmetric(S, check=False)

        vanilla_t = timer(lambda: torch.linalg.eig(S))
        struct_t  = timer(lambda: sym.eig())
        row(n, vanilla_t, struct_t, "torch eigh vs eig")

    hdr("PyTorch — Triangular solve vs linalg.solve")
    for n in sizes:
        T = torch.triu(torch.randn(n, n))
        b = torch.randn(n, 1)
        tri = as_triangular(T, lower=False, check=False)

        vanilla_t = timer(lambda: torch.linalg.solve(T, b))
        struct_t  = timer(lambda: tri.solve(b))
        row(n, vanilla_t, struct_t, "solve_triangular vs solve")


if __name__ == "__main__":
    main()
