"""Correlation tensor and its *-palindromic symmetry (Section 2.2 of the paper).

Conventions
-----------
* Signals are stored as an array ``X`` of shape ``(d, N)``, row ``i`` being
  ``x_i``; the stacked vector ``x = col(x_1, ..., x_d)`` is ``X.reshape(-1)``.
* The correlation tensor ``G`` has shape ``(d, d, 2N-1)`` with tubes
  ``G[i, j, :] = x_i * x_j`` (eq. (3)), where
  ``(x_i * x_j)[k] = sum_n x_i[n] conj(x_j[n - l])``, ``l = k - (N-1)``.
"""

import numpy as np


def corr_tensor(X):
    """Correlation tensor of the signals ``X`` (shape ``(..., d, N)``).

    Leading batch dimensions are supported. Computed exactly with an FFT of
    length ``2N-1`` (the correlation support has exactly ``2N-1`` lags, so the
    circular correlation has no aliasing).
    """
    X = np.asarray(X, dtype=np.complex128)
    N = X.shape[-1]
    L = 2 * N - 1
    F = np.fft.fft(X, n=L, axis=-1)
    # circular correlation r[l mod L] = sum_n x_i[n] conj(x_j[n - l])
    r = np.fft.ifft(F[..., :, None, :] * np.conj(F[..., None, :, :]), axis=-1)
    # shift so that index k corresponds to lag l = k - (N-1)
    return np.roll(r, N - 1, axis=-1)


def cflip(a):
    """Conjugate reversal along the last axis: ``cflip(a)[k] = conj(a[2N-2-k])``."""
    return np.conj(a[..., ::-1])


def proj_sym(G):
    """Orthogonal projector onto the symmetric set C_sym, eq. (35).

    ``[P(G)]_{ij,:} = (G_{ij,:} + cflip(G_{ji,:})) / 2``.
    """
    return 0.5 * (G + np.swapaxes(cflip(G), 0, 1))
