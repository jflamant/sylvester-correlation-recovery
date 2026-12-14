# Code for "Recovering multiple signals from noisy correlation measurements via full Sylvester subresultants"

A. Fazzi, J. Flamant, K. Usevich. Submitted to *Signal Processing*.

This repository contains the Python implementation of the spectral initializations of Algorithm 1 (`SVD-partial`, `SVD-full`, `SVD-full-sym`), the maximum-likelihood refinement by Levenberg–Marquardt, the Cramér–Rao bound, and the scripts that reproduce the figures and the table of Section 6.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13:

    uv sync

## Reproducing the numerical experiments

| Paper | Script | Output in `results/` | Run time* |
|---|---|---|---|
| Fig. 1 and Table 1 (Section 6.1) | `scripts/exp_success.py` | `success_snr15_hist.pdf`, `success_table.tex` | about 3 h |
| Fig. 2 (Section 6.2) | `scripts/exp_direct.py` | `direct.pdf` | about 1 h |
| Fig. 3 (Section 6.3) | `scripts/exp_ppr.py` | `ppr.pdf` | about 2 h |

Run a script with, e.g.,

    uv run python scripts/exp_direct.py

The simulation results are saved in `results/*.npz` and are included in this repository.
When a result file exists with the same settings, the script only redraws the figure from it, which takes a few seconds; pass `--force` to rerun the simulation.
All scripts use a fixed random seed.

\*Solver time recorded on an Apple M1 Max with Python 3.13; the wall time is somewhat longer.

`exp_success.py` also writes histograms at 5 and 40 dB (`success_snr5_hist.pdf`, `success_snr40_hist.pdf`), which are not shown in the paper.

## Package layout

`src/sylvester_correlation_recovery/`:

- `correlations.py`: correlation tensor and its symmetry (Section 2).
- `subresultants.py`: partial and full Sylvester subresultant matrices (Section 4).
- `operators.py`: linear measurement maps, direct and polarimetric phase retrieval (Section 2.3, Appendix B).
- `recovery.py`: smallest right singular vector, scale fit, and Levenberg–Marquardt refinement with `scipy.optimize.least_squares` (Section 5).
- `methods.py`: the starting points compared in Section 6 (three spectral initializations and a random start) followed by LM.
- `crb.py`: Jacobian of the forward map and Cramér–Rao bound (Appendix A).

## Use of generative AI

The scripts and this documentation were prepared with the help of Claude (Anthropic); see the declaration of generative AI use in the paper.