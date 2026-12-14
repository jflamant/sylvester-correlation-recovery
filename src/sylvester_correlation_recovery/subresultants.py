"""Sylvester subresultant matrices (Section 4 of the paper).

Conventions (same as the paper):

- A polynomial P(z) = p_0 + p_1 z + ... + p_L z^L is stored as its coefficient
  vector p = coeff{P(z)} = [p_0, p_1, ..., p_L], in ascending powers of z.
  Warning: numpy.polyval and numpy.roots use the opposite (descending) order.
- The correlation tensor G has shape (d, d, 2N-1). The tube G[i, j, :] is the
  correlation vector gamma_ij, i.e. the coefficient vector of the correlation
  polynomial Gamma_ij(z), of degree at most L = 2N-2.
- The signals are the rows of an array X of shape (d, N). The stacked vector
  x = col(x_1, ..., x_d), of length dN, is X.reshape(-1).
- Python indices start at 0, paper indices at 1: the paper's x_1 is X[0],
  and the paper's column j of G is G[:, j-1, :].
"""

import numpy as np


def multiplication_matrix(p, K):
    """Multiplication matrix M_K(p), eq. (17).

    p is the coefficient vector of P(z), of length L+1. The matrix has size
    (L+K+1) x (K+1). For Q(z) of degree at most K with coefficient vector q,
    M_K(p) @ q is the coefficient vector of P(z)Q(z).
    """
    L = len(p) - 1
    M = np.zeros((L + K + 1, K + 1), dtype=complex)
    for col in range(K + 1):
        # column number col contains p, shifted down by col rows
        M[col:col + L + 1, col] = p
    return M


def sylvester_subresultant(polys, K):
    """Generalized Sylvester subresultant S_K(p_1, ..., p_d), eq. (19).

    polys is a list of d coefficient vectors, all of length L+1: polys[0] is
    p_1, polys[1] is p_2, and so on. Block row i (i = 1, ..., d-1) is

        [ M_K(p_{i+1})   0 ... 0   -M_K(p_1)   0 ... 0 ],

    with -M_K(p_1) in block column i+1. The matrix has size
    (d-1)(L+K+1) x d(K+1).
    """
    d = len(polys)
    L = len(polys[0]) - 1
    block_height = L + K + 1
    block_width = K + 1

    S = np.zeros(((d - 1) * block_height, d * block_width), dtype=complex)
    minus_M_p1 = -multiplication_matrix(polys[0], K)

    for i in range(1, d):
        row_start = (i - 1) * block_height
        row_end = i * block_height

        # first block column: M_K(p_{i+1})
        S[row_start:row_end, 0:block_width] = multiplication_matrix(polys[i], K)

        # block column i+1 (paper numbering): -M_K(p_1)
        col_start = i * block_width
        col_end = (i + 1) * block_width
        S[row_start:row_end, col_start:col_end] = minus_M_p1

    return S


def partial_subresultant(G, j):
    """j-th partial subresultant S_part^j(G), eq. (22).

    S_part^j(G) = S_{N-1}(G[0, j, :], ..., G[d-1, j, :]) is built from the
    column j of the correlation tensor G (shape (d, d, 2N-1)). The Python
    index j = 0, ..., d-1 is the paper's column j+1.
    The matrix has size (d-1)(3N-2) x dN.
    """
    d = G.shape[0]
    N = (G.shape[2] + 1) // 2

    column_polys = []
    for i in range(d):
        column_polys.append(G[i, j, :])

    return sylvester_subresultant(column_polys, N - 1)


def full_subresultant(G):
    """Full subresultant S_full(G), eq. (23).

    Vertical stack of the partial subresultants S_part^j(G), j = 0, ..., d-1.
    The matrix has size d(d-1)(3N-2) x dN.
    """
    d = G.shape[0]

    blocks = []
    for j in range(d):
        blocks.append(partial_subresultant(G, j))

    return np.vstack(blocks)