"""Polarimetric phase retrieval experiment (Section 6.3): squared relative error vs SNR.

The polarization vectors are the 4 optimal (tetrahedral) ones, and the
intensities are corrupted by real Gaussian noise. Runs the Monte Carlo
simulation, saves the results to ``results/ppr.npz`` and plots them against
the CRB. The simulation is skipped when that file already exists with the
same settings; pass ``--force`` to recompute.

    uv run python scripts/exp_ppr.py [--force]
"""

import argparse
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sylvester_correlation_recovery.correlations import corr_tensor
from sylvester_correlation_recovery.crb import crb
from sylvester_correlation_recovery.methods import SVD_full, SVD_full_sym, SVD_partial, add_noise, lm_refined
from sylvester_correlation_recovery.operators import PPROperator

SETTINGS = dict(SNRdBs=np.arange(20, 80, 5), Nmc=100, rng_seed=20261001, N=128)
METHODS = {
    "partial": SVD_partial,
    "full": SVD_full,
    "full_sym": SVD_full_sym,
    "lm_sym": partial(lm_refined, real_noise=True, verbose=1, return_res=True),
}
LABELS = {"partial": "SVD-partial", "full": "SVD-full", "full_sym": "SVD-full-sym", "lm_sym": "LM (init SVD-full-sym)"}
RESULTS = Path(__file__).resolve().parent.parent / "results" / "ppr.npz"


def run(SNRdBs, Nmc, rng_seed, N):
    rng = np.random.default_rng(rng_seed)
    op = PPROperator.tetrahedral(N)
    X = rng.standard_normal((op.d, N)) + 1j * rng.standard_normal((op.d, N))
    y0 = op.forward(corr_tensor(X))

    res = {f"{key}_{name}": np.zeros((len(SNRdBs), Nmc)) for name in METHODS for key in ("err", "time")}
    res["nit_lm_sym"] = np.zeros((len(SNRdBs), Nmc), dtype=int)
    for i, snr_db in enumerate(SNRdBs):
        for nmc in range(Nmc):
            y, _ = add_noise(y0, snr_db, rng=rng, real=True)
            Ghat = op.pinv(y)
            for name, method in METHODS.items():
                _, err, t, *lm_res = method(Ghat, X, op)   # LM also returns its OptimizeResult
                res[f"err_{name}"][i, nmc] = err**2      # squared rel-err
                res[f"time_{name}"][i, nmc] = t          # seconds
                if lm_res:
                    res[f"nit_{name}"][i, nmc] = lm_res[0].njev   # LM iterations
        print(f"SNR {snr_db:3d} dB done")

    sigma2 = np.linalg.norm(y0) ** 2 / (y0.size * 10 ** (SNRdBs / 10))
    return dict(X=X, crb=sigma2 * crb(X, op, real_noise=True), **res)


def load_or_run(path, force=False):
    """Results stored at ``path`` if computed with ``SETTINGS``, else rerun and save."""
    if path.exists() and not force:
        with np.load(path) as f:
            data = dict(f)
        if all(k in data and np.array_equal(data[k], v) for k, v in SETTINGS.items()):
            print(f"loaded {path}")
            return data
        print(f"{path} was computed with other settings, recomputing")
    data = {**SETTINGS, **run(**SETTINGS)}
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **data)
    print(f"saved {path}")
    return data


def _axes():
    fig, ax = plt.subplots()
    # the 10 default colors, each paired with a marker
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
    ax.set_prop_cycle(plt.rcParams["axes.prop_cycle"] + plt.cycler(marker=markers))
    return fig, ax


def plot(data):
    fig, ax = _axes()
    for name, label in LABELS.items():
        ax.semilogy(data["SNRdBs"], data[f"err_{name}"].mean(axis=-1), label=label)
    ax.semilogy(data["SNRdBs"], data["crb"], "k--", label="CRB")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("mean squared relative error")
    ax.grid()
    ax.legend()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="recompute even if the results file exists")
    args = parser.parse_args()

    data = load_or_run(RESULTS, force=args.force)
    plot(data).savefig(RESULTS.with_suffix(".pdf"), bbox_inches="tight")
    plt.show()
