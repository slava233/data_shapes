import numpy as np
from data_shapes import as_symmetric, as_triangular, as_diagonal, as_banded

# Symmetric matrix
A = np.array([[4.0, 2.0], [2.0, 3.0]])
sym = as_symmetric(A)
print("Eigenvalues:", sym.eig()[0])

# Triangular solve
T = np.array([[2.0, 1.0], [0.0, 3.0]])
b = np.array([5.0, 6.0])
tri = as_triangular(T, lower=False)
print("Solution:", tri.solve(b))

# Diagonal
d = np.array([1.0, 2.0, 4.0])
diag = as_diagonal(d)
print("Determinant:", diag.det())