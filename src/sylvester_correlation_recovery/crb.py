import numpy as np

from .correlations import cflip


def correlation_jacobian(X):
    """Jacobian of theta = [Re x; Im x] -> vec(G(x)), of shape (d*d*Q, 2*d*N).

    Closed form: gamma_ij = M(cflip(x_j)) x_i = M(x_i) R conj(x_j), with M(a)
    the Q x N multiplication matrix (M(a)[k, n] = a[k - n]) and R the reversal,
    so d gamma_ij = M(cflip(x_j)) dx_i + M(x_i) R conj(dx_j).
    """
    X = np.asarray(X, dtype=complex)
    d, N = X.shape
    Q = 2 * N - 1
    # M(a)[k, n] = a[k - n], read from a zero-padded copy of a
    idx = np.arange(Q)[:, None] - np.arange(N)[None, :] + N - 1
    pad = np.zeros((2, d, 3 * N - 2), dtype=complex)
    pad[0, :, N - 1:2 * N - 1] = cflip(X)
    pad[1, :, N - 1:2 * N - 1] = X
    T = pad[:, :, idx]
    Mt = T[0]                    # Mt[j] = d gamma_ij / d x_i
    Mr = T[1, :, :, ::-1]        # Mr[i] = d gamma_ij / d conj(x_j)

    # axes (j, i, k) index the rows of vec(G), axes (p, n) the entries of x
    r = np.arange(d)
    Dx = np.zeros((d, d, Q, d, N), dtype=complex)
    Dc = np.zeros((d, d, Q, d, N), dtype=complex)
    Dx[:, r, :, r, :] = Mt       # Dx[j, i, :, i, :] = Mt[j]
    Dc[r, :, :, r, :] = Mr       # Dc[j, i, :, j, :] = Mr[i]

    J = np.empty((d, d, Q, 2, d, N), dtype=complex)
    J[:, :, :, 0] = Dx + Dc          # d / d Re x
    J[:, :, :, 1] = 1j * (Dx - Dc)   # d / d Im x
    return J.reshape(d * d * Q, 2 * d * N)


def crb(X, op, real_noise=False):
    """CRB on E||x_al - x||^2 / ||x||^2, for unit noise variance (multiply by sigma^2).

    Fisher information F = c Re(J^H W J) / sigma^2, with J the Jacobian of
    vec(G), W = A^H A, and c = 2 for circular complex noise, c = 1 for real
    noise. F is singular along the global-phase direction [-Im x; Re x]; the
    aligned error is orthogonal to it, so the bound is tr(F^+).
    """
    J = correlation_jacobian(X)
    F = (1 if real_noise else 2) * np.real(J.conj().T @ op.weight() @ J)
    lam = np.linalg.eigvalsh(F)                          # ascending, lam[0] ~ 0 (phase)
    return np.sum(1 / lam[1:]) / np.linalg.norm(X) ** 2