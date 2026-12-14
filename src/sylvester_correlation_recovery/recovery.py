import numpy as np
from scipy.optimize import least_squares

from .correlations import corr_tensor
from .crb import correlation_jacobian


def smallest_right_singular(S):
    """Unit-norm right singular vector of ``S`` for its smallest singular value."""
    _, _, Vh = np.linalg.svd(S, full_matrices=False)
    return np.conj(Vh[-1])


def fit_scale(V, y, op):
    """rho = argmin_{t >= 0} ||y - t A(G(v))||^2, eq. (36)."""    
    Av = op.forward(corr_tensor(V))
    return max(np.real(np.vdot(Av, y)), 0.0) / np.real(np.vdot(Av, Av))


def extract_signals(G_hat, structure, y, op, **kwargs):
    """Algorithm 1: signals from the smallest right singular vector of ``structure(G_hat)``.

    ``structure`` is any callable ``G -> S(G)`` returning a matrix with ``d*N``
    columns ordered as ``col(x_1, ..., x_d)``, e.g. ``full_subresultant`` or
    ``partial_subresultant`` (with ``j`` passed in ``kwargs``).
    The scale is fitted to the measurements ``y = A(G)``,
    eq. (36).
    Returns ``X_hat`` of shape ``(d, N)``.
    """
    d, N = G_hat.shape[0], (G_hat.shape[2] + 1) // 2
    S = structure(G_hat, **kwargs)
    if S.shape[1] != d * N:
        raise ValueError(f"structure must return {d * N} columns, got {S.shape[1]}")
    V = smallest_right_singular(S).reshape(d, N)
    rho = fit_scale(V, y, op)
    return np.sqrt(rho) * V


def refine_lm(X0, y, op, real_noise=False, **kwargs):
    """ML refinement argmin_x ||y - A(G(x))||^2 by Levenberg-Marquardt, started at ``X0``.

    Runs over theta = [Re x; Im x], with the complex residual split into real
    and imaginary parts (only the real part with ``real_noise``, e.g. PPR
    intensities), using ``scipy.optimize.least_squares`` (MINPACK LM unless
    another ``method`` is given). Extra keyword arguments go to the solver.
    Returns ``X_hat`` of shape ``(d, N)`` and the ``OptimizeResult``.
    """
    d, N = X0.shape

    def unpack(theta):
        return (theta[:d * N] + 1j * theta[d * N:]).reshape(d, N)

    def split(z):
        return z.real if real_noise else np.concatenate([z.real, z.imag])

    def fun(theta):
        return split(op.forward(corr_tensor(unpack(theta))) - y)

    def jac(theta):
        return split(op.matmat(correlation_jacobian(unpack(theta))))

    theta0 = np.concatenate([X0.real.ravel(), X0.imag.ravel()])
    kwargs.setdefault("method", "lm")   # MINPACK
    res = least_squares(fun, theta0, jac=jac, **kwargs)
    return unpack(res.x), res


def align(x_hat, x):
    """Global unimodular alignment ``beta = <x_hat, x> / |<x_hat, x>|`` (``beta = 1`` if zero)."""
    ip = np.vdot(x_hat, x)
    beta = ip / abs(ip) if abs(ip) > 0 else 1.0
    return beta * x_hat


def rel_err(X_hat, X):
    """Relative reconstruction error after unimodular alignment."""
    x_hat, x = np.ravel(X_hat), np.ravel(X)
    return float(np.linalg.norm(x - align(x_hat, x)) / np.linalg.norm(x))
