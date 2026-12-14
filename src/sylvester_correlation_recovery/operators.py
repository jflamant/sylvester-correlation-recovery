"""Linear measurement operators y = A(G) and their induced weight W = A^H A
(Section 2.3 and Appendix B of the paper).

Conventions
-----------
* The correlation tensor ``G`` has shape ``(d, d, Q)`` with ``Q = 2N-1``
  (see correlations.py).
* ``vec(G)`` concatenates the tubes column-major over ``(i, j)``:
  ``vec(G) = col(g_11, g_21, ..., g_d1, g_12, ..., g_dd)``, as in
  eq. (40). Entry ``G[i, j, k]`` sits at index
  ``(j*d + i)*Q + k``, so the tubes of column ``j`` (partial structure) are
  contiguous, and ``vec(G).reshape(d*d, Q)`` has the tubes as rows.
* An operator maps ``G`` to ``y = A(G)`` in C^M, with matrix representation
  ``A(G) = A @ vec(G)``. The weight is ``W = A^H A``, eq.
  (45), so that ``||G||_W = ||A(G)||_2``.
"""

import numpy as np
import scipy.fft


def vec(G):
    """vec(G), column-major over (i, j), tubes kept contiguous."""
    return np.swapaxes(G, 0, 1).reshape(-1)


def unvec(g, d):
    """Inverse of ``vec``: vector of length d*d*Q -> tensor of shape (d, d, Q)."""
    return np.swapaxes(np.reshape(g, (d, d, -1)), 0, 1)


class MeasurementOperator:
    """Linear map A : C^{d x d x Q} -> C^M, eq. (6).

    Subclasses implement ``forward``, ``adjoint``, ``matmat`` (A @ V), the
    weight ``weight`` (W = A^H A) and ``solve_weight`` (solves with W).
    """

    def __init__(self, d, N, M):
        self.d = d
        self.N = N
        self.Q = 2 * N - 1
        self.M = M

    @property
    def n_params(self):
        """Number of tensor coefficients, d*d*Q."""
        return self.d * self.d * self.Q

    def forward(self, G):
        """y = A(G)."""
        raise NotImplementedError

    def adjoint(self, y):
        """A^*(y), the tensor such that <A(G), y> = <G, A^*(y)> for all G."""
        raise NotImplementedError

    def pinv(self, y):
        """Least-squares estimate G0 = A^dagger(y), eq. (34).

        Solves the normal equations W vec(G0) = A^H y (A is injective).
        """
        return self.solve_weight(self.adjoint(y))


class DirectOperator(MeasurementOperator):
    """Direct observation of the tensor, A(G) = vec(G) (Sections 6.1 and 6.2); W = I."""

    def __init__(self, d, N):
        super().__init__(d, N, M=d * d * (2 * N - 1))

    def forward(self, G):
        return vec(G)

    def adjoint(self, y):
        return unvec(y, self.d)

    def matmat(self, V):
        return V

    def weight(self):
        return np.eye(self.n_params)

    def solve_weight(self, D):
        return np.array(D, dtype=complex)


class PPROperator(MeasurementOperator):
    """Polarimetric Fourier phase retrieval, Appendix B.

    y = (C kron Omega) vec(G), eq. (52), with
      * Omega[q, k] = exp(-2j pi q (k - N + 1) / Q), the phase-corrected DFT;
      * C of shape (P, d*d), with p-th row c_p = conj(b_p) kron b_p.
    B has shape (d, P), column p being the polarization vector b_p. The
    measurements are ordered as col(y_00, y_10, ..., y_{Q-1,P-1}), i.e.
    ``y.reshape(P, Q)[p, q] = y_{q,p}``. The paper uses d = 2, but nothing
    below depends on it.
    """

    def __init__(self, B, N):
        B = np.asarray(B, dtype=complex)
        d, P = B.shape
        super().__init__(d, N, M=P * (2 * N - 1))
        self.B = B
        self.P = P
        self.C = np.stack([np.kron(B[:, p].conj(), B[:, p]) for p in range(P)])
        # Omega @ g = phase * fft(g)
        self._phase = np.exp(2j * np.pi * np.arange(self.Q) * (N - 1) / self.Q)

    @classmethod
    def tetrahedral(cls, N):
        """The optimal P = 4 polarization vectors (d = 2).

        Their Stokes vectors are the vertices of a regular tetrahedron inscribed
        in the Poincare sphere, so |b_p^H b_q|^2 = 1/3 for p != q and C^H C has
        eigenvalues 2 and 2/3 (x3), the smallest condition number for P = 4.
        """
        S = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]).T / np.sqrt(3)
        # b = [cos(theta/2), exp(i phi) sin(theta/2)] has Stokes vector
        # (cos theta, sin theta cos phi, sin theta sin phi)
        theta = np.arccos(S[0])
        phi = np.arctan2(S[2], S[1])
        B = np.stack([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
        return cls(B, N)

    def forward(self, G):
        tubes = vec(G).reshape(self.d * self.d, self.Q)
        return (self.C @ (self._phase * np.fft.fft(tubes, axis=-1))).reshape(-1)

    def adjoint(self, y):
        U = self.C.conj().T @ np.reshape(y, (self.P, self.Q))
        # Omega^H @ u = Q * ifft(conj(phase) * u)
        tubes = self.Q * np.fft.ifft(self._phase.conj() * U, axis=-1)
        return unvec(tubes, self.d)

    def matmat(self, V):
        """(C kron Omega) @ V: Omega by FFT along the lags (threaded over the
        columns), then C."""
        tubes = np.reshape(V, (self.d * self.d, self.Q, -1))
        U = self._phase[:, None] * scipy.fft.fft(tubes, axis=1, workers=-1)
        return (self.C @ U.reshape(self.d * self.d, -1)).reshape(self.M, -1)

    def weight(self):
        """W = Q (C^H C kron I_Q)"""
        return self.Q * np.kron(self.C.conj().T @ self.C, np.eye(self.Q))

    def solve_weight(self, D):
        """W^{-1} = (1/Q) ((C^H C)^{-1} kron I_Q): one d^2 x d^2 solve for all lags."""
        tubes = vec(D).reshape(self.d * self.d, self.Q)
        return unvec(np.linalg.solve(self.C.conj().T @ self.C, tubes) / self.Q, self.d)
