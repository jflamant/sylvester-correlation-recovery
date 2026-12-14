"""Noise model and reconstruction strategies compared in the experiments (Section 6).

Each strategy takes the least-squares estimate ``Ghat = A^dagger(y)``, the
ground truth ``X`` and the operator ``op``, and returns the estimate ``X_hat``,
its relative error and its execution time in seconds. The measurements are
taken as ``A(Ghat)``, the projection of ``y`` onto range(A), which gives the
same scale fit and LM solution as ``y``.
"""

import time

import numpy as np

from .correlations import proj_sym
from .recovery import extract_signals, refine_lm, rel_err
from .subresultants import full_subresultant, partial_subresultant


def add_noise(y, snr_db, rng=None, real=False):
    """y + e with SNR = ||y||^2 / (M sigma^2), as in Section 6.

    ``real=True`` draws real Gaussian noise (e.g. PPR intensities), otherwise
    circular complex Gaussian noise with E|e_m|^2 = sigma^2.
    ``snr_db=np.inf`` gives sigma = 0. Returns the noisy vector and sigma.
    """
    rng = np.random.default_rng(rng)
    M = y.size
    sigma = np.linalg.norm(y) / np.sqrt(M * 10 ** (snr_db / 10))
    if real:
        e = rng.standard_normal(M)
    else:
        e = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
    return y + sigma * e, sigma

def strongest_signal(G):
    """Index j maximizing Re G[j, j, N-1], the zero-lag estimate of ||x_j||^2."""
    N = (G.shape[2] + 1) // 2
    return int(np.argmax(np.diagonal(G[:, :, N - 1]).real))


def _alg1(Ghat, X, op, structure, sym=False, **kwargs):
    """Algorithm 1 on ``Ghat``, or on its projection onto C_sym if ``sym``."""
    t0 = time.perf_counter()
    X_hat = extract_signals(proj_sym(Ghat) if sym else Ghat, structure,
                            op.forward(Ghat), op, **kwargs)
    t = time.perf_counter() - t0
    return X_hat, rel_err(X_hat, X), t


def SVD_partial(Ghat, X, op, j='strongest'):
    if j == 'strongest':
        j = strongest_signal(Ghat)
    return _alg1(Ghat, X, op, partial_subresultant, j=j)


def SVD_full(Ghat, X, op):
    return _alg1(Ghat, X, op, full_subresultant)


def SVD_full_sym(Ghat, X, op):
    return _alg1(Ghat, X, op, full_subresultant, sym=True)


def lm_refined(Ghat, X, op, init=SVD_full_sym, rng=None, return_res=False, **kwargs):
    """``init`` followed by ``refine_lm``; the time includes ``init``.

    ``init="random"`` starts from a Gaussian X0 drawn with ``rng``, scaled to
    ||X0||^2 = sum_i Ghat[i, i, N-1], the zero-lag estimate of ||x||^2.
    Extra keyword arguments go to ``refine_lm`` (e.g. ``real_noise``, ``verbose``).
    With ``return_res``, also returns the ``OptimizeResult`` of ``refine_lm``;
    its ``njev`` is the number of LM iterations (one Jacobian per iteration)
    and its ``time_init`` the time of ``init`` alone, in seconds.
    """
    t0 = time.perf_counter()
    if init == "random":
        d, N = Ghat.shape[0], (Ghat.shape[2] + 1) // 2
        rng = np.random.default_rng(rng)
        V = rng.standard_normal((d, N)) + 1j * rng.standard_normal((d, N))
        X0 = V * np.sqrt(np.trace(Ghat[:, :, N - 1]).real) / np.linalg.norm(V)
    else:
        X0, _, _ = init(Ghat, X, op)
    t_init = time.perf_counter() - t0
    X_hat, res = refine_lm(X0, op.forward(Ghat), op, **kwargs)
    t = time.perf_counter() - t0
    if return_res:
        res.time_init = t_init
        return X_hat, rel_err(X_hat, X), t, res
    return X_hat, rel_err(X_hat, X), t