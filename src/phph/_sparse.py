"""
Helpers for the sparse blocks of the generator of the quasi-birth-death (QBD)
process. The blocks are stored as SciPy sparse arrays, and these helpers keep the
code that uses them independent of the SciPy version (sums of sparse arrays and
Kronecker products return different types in different versions).
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

# matrices with fewer rows or columns than this are kept dense in the products
# that are repeated many times, where SciPy's overhead makes sparse slower
denselimit = 128


def csr(mat) -> sp.csr_array:
    """
    Returns a matrix as a sparse array in CSR format, leaving out the zeros.

    Args:
        mat: The matrix, dense (np.array) or sparse.

    Returns:
        sp.csr_array: The matrix in CSR format.
    """
    mat = sp.csr_array(mat)
    mat.eliminate_zeros()
    return mat


def identity(n: int) -> sp.csr_array:
    """
    Returns the identity matrix of size n as a sparse array in CSR format.

    Args:
        n (int): The size.

    Returns:
        sp.csr_array: The identity matrix.
    """
    return sp.csr_array(sp.identity(n, format="csr"))


def kron(a, b) -> sp.csr_array:
    """
    Returns the Kronecker product of two matrices as a sparse array in CSR format.

    Args:
        a: The left matrix, dense (np.array) or sparse.
        b: The right matrix, dense (np.array) or sparse.

    Returns:
        sp.csr_array: The Kronecker product.
    """
    return csr(sp.kron(csr(a), csr(b), format="csr"))


def diagonal(values: np.array) -> sp.csr_array:
    """
    Returns a diagonal matrix as a sparse array in CSR format.

    Args:
        values (np.array): The diagonal (1-D array).

    Returns:
        sp.csr_array: The diagonal matrix.
    """
    values = np.asarray(values, dtype=float).ravel()
    idx = np.arange(values.size)
    return sp.csr_array((values, (idx, idx)), shape=(values.size, values.size))


def forproducts(mat):
    """
    Returns a matrix in the format that is fastest for many repeated products
    mat @ X with a dense, C-contiguous X: dense below denselimit rows or columns
    and CSR otherwise.

    Args:
        mat: The matrix, dense (np.array) or sparse.

    Returns:
        np.array or sp.csr_array: The matrix.
    """
    if min(mat.shape) < denselimit:
        return dense(mat)
    return csr(mat)


def dense(mat) -> np.array:
    """
    Returns a matrix as a dense NumPy array.

    Args:
        mat: The matrix, dense (np.array) or sparse.

    Returns:
        np.array: The dense matrix.
    """
    if sp.issparse(mat):
        return mat.toarray()
    return np.asarray(mat, dtype=float)


def rowsums(mat) -> np.array:
    """
    Returns the row sums of a matrix.

    Args:
        mat: The matrix, dense (np.array) or sparse.

    Returns:
        np.array: The row sums (1-D array).
    """
    return np.asarray(mat.sum(axis=1), dtype=float).ravel()


def nonzerorows(mat) -> np.array:
    """
    Returns the indices of the rows of a matrix that hold a non-zero element.

    Args:
        mat: The matrix, dense (np.array) or sparse.

    Returns:
        np.array: The row indices (1-D array).
    """
    return np.flatnonzero(rowsums(abs(mat)))


def nonzerocols(mat) -> np.array:
    """
    Returns the indices of the columns of a matrix that hold a non-zero element.

    Args:
        mat: The matrix, dense (np.array) or sparse.

    Returns:
        np.array: The column indices (1-D array).
    """
    return np.flatnonzero(np.asarray(abs(mat).sum(axis=0), dtype=float).ravel())


def rightsolverows(mat, solvemat) -> tuple:
    """
    Returns the rows of mat solvemat^-1 that are not zero, i.e. those where mat
    holds a non-zero element. solvemat is factorized with sparse LU if it is
    sparse and with dense LU otherwise.

    Args:
        mat: The left matrix, dense (np.array) or sparse.
        solvemat: The square matrix to invert, dense (np.array) or sparse.

    Returns:
        tuple: The indices of the rows (1-D array) and the rows of the product
            (dense matrix with one row per index).
    """
    rows = nonzerorows(mat)
    if rows.size == 0:
        return rows, np.zeros((0, solvemat.shape[0]))
    # x solvemat = m  <=>  solvemat' x' = m'
    rhs = np.ascontiguousarray(dense(mat[rows, :]).T)
    if sp.issparse(solvemat):
        sol = splu(sp.csc_array(solvemat.T)).solve(rhs)
    else:
        sol = np.linalg.solve(np.transpose(solvemat), rhs)
    return rows, np.ascontiguousarray(sol.T)


def rightsolve(mat, solvemat) -> np.array:
    """
    Returns mat solvemat^-1 as a dense matrix. The rows of mat that are zero give
    zero rows, so only the other rows are solved for (see rightsolverows).

    Args:
        mat: The left matrix, dense (np.array) or sparse.
        solvemat: The square matrix to invert, dense (np.array) or sparse.

    Returns:
        np.array: The product mat solvemat^-1 (matrix).
    """
    rows, block = rightsolverows(mat, solvemat)
    out = np.zeros((mat.shape[0], solvemat.shape[0]))
    out[rows, :] = block
    return out
