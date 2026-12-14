"""Robustness experiment (Section 6.1): success rate and LM iterations per starting point.

Direct observation. Each trial draws a new ground truth and new noise, and LM
is run from every starting point on the same measurements. For each SNR in
SNR_DBS, runs the Monte Carlo simulation, saves the results to
``results/success_snr<SNR>.npz`` and plots the histograms of the squared
relative error / CRB and of the number of LM iterations. Also writes the table
of success rates and median iterations to ``results/success_table.tex``. A
simulation is skipped when its file already exists with the same settings;
pass ``--force`` to recompute.

    uv run python scripts/exp_success.py [--force]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sylvester_correlation_recovery.correlations import corr_tensor
from sylvester_correlation_recovery.crb import crb
from sylvester_correlation_recovery.methods import SVD_full, SVD_full_sym, SVD_partial, add_noise, lm_refined
from sylvester_correlation_recovery.operators import DirectOperator

SNR_DBS = [5, 15, 40]
SETTINGS = dict(Nmc=200, rng_seed=20261001, d=5, N=32)
SUCCESS_RATIO = 3   # success: squared error <= 3 CRB, as in Section 6.1
INITS = {  # key: (init passed to lm_refined, label)
    "partial": (SVD_partial, "SVD-partial"),
    "full": (SVD_full, "SVD-full"),
    "full_sym": (SVD_full_sym, "SVD-full-sym"),
    "random": ("random", "random"),
}
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run(snr_db, Nmc, rng_seed, d, N):
    rng = np.random.default_rng(rng_seed)            # X and noise: the same draws at every SNR
    init_rng = np.random.default_rng(rng_seed + 1)   # random LM starts, separate stream
    op = DirectOperator(d, N)

    res = {}
    for key in INITS:
        res[f"err_{key}"] = np.zeros(Nmc)
        res[f"nit_{key}"] = np.zeros(Nmc, dtype=int)
        res[f"time_init_{key}"] = np.zeros(Nmc)
        res[f"time_lm_{key}"] = np.zeros(Nmc)
    crbs = np.zeros(Nmc)

    for nmc in range(Nmc):
        X = rng.standard_normal((d, N)) + 1j * rng.standard_normal((d, N))
        y, sigma = add_noise(op.forward(corr_tensor(X)), snr_db, rng=rng, real=False)
        Ghat = op.pinv(y)
        crbs[nmc] = sigma**2 * crb(X, op)
        for key, (init, _) in INITS.items():
            _, err, t, lm_res = lm_refined(Ghat, X, op, init=init, rng=init_rng,
                                           verbose=0, return_res=True)
            res[f"err_{key}"][nmc] = err**2      # squared rel-err
            res[f"nit_{key}"][nmc] = lm_res.njev   # LM iterations
            res[f"time_init_{key}"][nmc] = lm_res.time_init       # seconds
            res[f"time_lm_{key}"][nmc] = t - lm_res.time_init     # seconds
        if (nmc + 1) % 50 == 0:
            print(f"SNR {snr_db:g} dB: {nmc + 1}/{Nmc} trials done")

    return dict(crb=crbs, **res)


def load_or_run(path, settings, force=False):
    """Results stored at ``path`` if computed with ``settings`` and the current INITS, else rerun and save."""
    if path.exists() and not force:
        with np.load(path) as f:
            data = dict(f)
        up_to_date = True
        for k, v in settings.items():
            if k not in data or not np.array_equal(data[k], v):
                up_to_date = False
        for key in INITS:
            if f"err_{key}" not in data or f"nit_{key}" not in data:
                up_to_date = False
        if up_to_date:
            print(f"loaded {path}")
            return data
        print(f"{path} is out of date, recomputing")
    data = {**settings, **run(**settings)}
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **data)
    print(f"saved {path}")
    return data


def success_and_nit(data, key):
    """Success rate (%) and median number of iterations of LM started from ``key``."""
    ratio = data[f"err_{key}"] / data["crb"]
    success = 100 * np.mean(ratio <= SUCCESS_RATIO)
    nit = np.median(data[f"nit_{key}"])
    return success, nit


def plot_histograms(data):
    """One row per starting point: squared error / CRB (left), LM iterations (right)."""
    # the same logarithmic bins for every row of a column
    ratios = []
    nits = []
    for key in INITS:
        ratios.append(data[f"err_{key}"] / data["crb"])
        nits.append(data[f"nit_{key}"])
    all_ratios = np.concatenate(ratios)
    all_nits = np.concatenate(nits)
    ratio_bins = np.logspace(np.log10(all_ratios.min()), np.log10(all_ratios.max()), 40)
    # centered on integers, so that no bin is empty for lack of an integer in it
    nit_bins = np.unique(np.round(np.logspace(np.log10(all_nits.min()), np.log10(all_nits.max() + 1), 40))) - 0.5

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(len(INITS), 2, figsize=(10, 1.6 * len(INITS)), sharex="col")
    for row, (key, (_, label)) in enumerate(INITS.items()):
        success, _ = success_and_nit(data, key)

        ax = axes[row, 0]
        ax.hist(ratios[row], bins=ratio_bins, color=colors[row])
        ax.axvline(1, color="k", ls="--")               # CRB
        ax.axvline(SUCCESS_RATIO, color="k", ls=":")    # success threshold
        ax.set_xscale("log")
        ax.set_ylabel("trials")
        ax.set_title(f"LM (init {label}), success {success:.1f} %", loc="left", fontsize="small")

        ax = axes[row, 1]
        ax.hist(nits[row], bins=nit_bins, color=colors[row])
        ax.set_xscale("log")
        ax.set_ylabel("trials")

    axes[-1, 0].set_xlabel("squared relative error / CRB")
    axes[-1, 1].set_xlabel("LM iterations")
    fig.suptitle(f"SNR = {data['snr_db']:g} dB, d = {data['d']}, N = {data['N']}, {data['Nmc']} trials")
    fig.tight_layout()
    return fig


def print_table(all_data):
    for data in all_data:
        print(f"SNR = {data['snr_db']:g} dB")
        for key, (_, label) in INITS.items():
            success, nit = success_and_nit(data, key)
            print(f"  LM (init {label:12s})  success {success:5.1f} %   median iterations {nit:5g}")


def write_latex_table(all_data, path):
    """Booktabs table: one row per starting point, two columns (success, iterations) per SNR."""
    n = len(all_data)
    lines = []
    lines.append(r"\begin{tabular}{l" + "rr" * n + "}")
    lines.append(r"\toprule")

    header = ""
    rules = ""
    subheader = "LM start"
    for i in range(n):
        snr_db = all_data[i]["snr_db"]
        header += r" & \multicolumn{2}{c}{" + f"{snr_db:g} dB" + "}"
        rules += r"\cmidrule(lr){" + f"{2 * i + 2}-{2 * i + 3}" + "}"
        subheader += r" & success (\%) & iterations"
    lines.append(header + r" \\")
    lines.append(rules)
    lines.append(subheader + r" \\")
    lines.append(r"\midrule")

    for key, (_, label) in INITS.items():
        row = label
        for data in all_data:
            success, nit = success_and_nit(data, key)
            row += f" & {success:.1f} & {nit:g}"
        lines.append(row + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n")
    print(f"saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="recompute even if the results files exist")
    args = parser.parse_args()

    all_data = []
    for snr_db in SNR_DBS:
        settings = dict(snr_db=snr_db, **SETTINGS)
        path = RESULTS_DIR / f"success_snr{snr_db:g}.npz"
        data = load_or_run(path, settings, force=args.force)
        all_data.append(data)
        plot_histograms(data).savefig(path.with_name(f"{path.stem}_hist.pdf"), bbox_inches="tight")

    print_table(all_data)
    write_latex_table(all_data, RESULTS_DIR / "success_table.tex")
    plt.show()
