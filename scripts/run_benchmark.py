#!/usr/bin/env python
"""Benchmark Fourier, wavelet, spline and Savitzky-Golay smoothing for BLI kinetic analysis.

Writes figures/ and results/. Usage: python scripts/run_benchmark.py [--reps 40]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blisignal import denoise, kinetics, simulate  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
SCENARIOS = {
    "slow binder (KD 10 nM)": simulate.Assay(kon=2e5, koff=2e-3),
    "fast binder (KD 10 nM)": simulate.Assay(kon=1e6, koff=1e-2),
    "low-signal binder (Rmax 0.15 nm)": simulate.Assay(kon=2e5, koff=2e-3, rmax=0.15),
}
NOISE_SD = [0.005, 0.01, 0.02, 0.04]          # nm; 0.005-0.01 nm is typical for Octet HIS1K/SA tips
NOISE_KW = dict(pink_sd_frac=0.5, n_spikes=3, spike_amp_frac=8.0, drift_per_s=0.0)
COLORS = {"raw": "#999999", "fourier": "#DD8452", "wavelet": "#55A868", "spline": "#4C72B0", "savgol": "#8172B3"}


def make_series(assay, sd, seed):
    return simulate.simulate_series(assay, white_sd=sd, seed=seed, pink_sd=sd * NOISE_KW["pink_sd_frac"],
                                    n_spikes=NOISE_KW["n_spikes"], spike_amp=sd * NOISE_KW["spike_amp_frac"])


def derivative(method, t, y_s, t_split):
    """dR/dt for the association phase: analytic derivative for the spline, finite differences otherwise."""
    m = t <= t_split
    if method == "spline":
        return denoise.spline_smooth(t[m], y_s[m]).derivative()(t[m])
    return np.gradient(y_s[m], t[m])


def one_rep(args):
    scen, sd, rep = args
    assay = SCENARIOS[scen]
    t, clean, noisy = make_series(assay, sd, seed=10_000 + rep)
    rows = []
    for method in denoise.METHODS:
        sm = np.vstack([denoise.smooth(method, t, y, assay.t_assoc, assay.rate_hz) for y in noisy])
        rmse = float(np.sqrt(np.mean((sm - clean) ** 2)))
        # fast-phase fidelity: error in the first 20 s of association and dissociation
        early = ((t > 0) & (t < 20)) | ((t > assay.t_assoc) & (t < assay.t_assoc + 20))
        rmse_early = float(np.sqrt(np.mean((sm[:, early] - clean[:, early]) ** 2)))
        fit = kinetics.global_fit(t, sm, assay.conc, assay.t_assoc)
        m = t <= assay.t_assoc
        # dR/dt-vs-R window: from 2 s to ~6 time constants of the fastest trace (at least 30 s)
        t_end = min(assay.t_assoc, max(30.0, 6.0 / (assay.kon * assay.conc.max() + assay.koff)))
        kobs = []
        for y_s in sm:
            d = derivative(method, t, y_s, assay.t_assoc)
            kobs.append(kinetics.kobs_from_derivative(t[m], y_s[m], d, assay.t_assoc, window=(2.0, t_end)))
        kon_d, koff_d = kinetics.kon_koff_from_kobs(assay.conc, np.array(kobs))
        rows.append(dict(scenario=scen, noise_sd=sd, rep=rep, method=method, rmse=rmse, rmse_early=rmse_early,
                         kon_err=100 * (fit.kon / assay.kon - 1), koff_err=100 * (fit.koff / assay.koff - 1),
                         kd_err=100 * (fit.kd / assay.kd - 1), kon_deriv_err=100 * (kon_d / assay.kon - 1)))
    return rows


def example_figures():
    assay = SCENARIOS["slow binder (KD 10 nM)"]
    t, clean, noisy = make_series(assay, 0.02, seed=1)
    i = 2  # 12.5 nM trace
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    axes[0].plot(t, noisy[i], color="#BBBBBB", lw=0.6, label="noisy trace")
    axes[0].plot(t, clean[i], color="k", lw=1.5, ls="--", label="ground truth")
    for mth in ["fourier", "wavelet", "spline", "savgol"]:
        s = denoise.smooth(mth, t, noisy[i], assay.t_assoc, assay.rate_hz)
        axes[0].plot(t, s, color=COLORS[mth], lw=1.2, label=mth)
        axes[1].plot(t, s - clean[i], color=COLORS[mth], lw=0.9)
    axes[0].axvline(assay.t_assoc, color="grey", lw=0.8); axes[0].set_ylabel("Response (nm)")
    axes[0].legend(ncol=3, fontsize=8); axes[0].set_title("12.5 nM analyte, white + 1/f noise + spikes (white SD 0.02 nm)")
    axes[1].axhline(0, color="k", lw=0.6); axes[1].set_ylabel("Smoothed - truth (nm)"); axes[1].set_xlabel("Time (s)")
    fig.tight_layout(); fig.savefig(FIG / "01_smoothing_example.png", dpi=160); plt.close(fig)

    # Power spectra: where signal ends and noise begins
    m = t <= assay.t_assoc
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for lab, y, c in [("ground truth", clean[i][m], "k"), ("noise only", (noisy[i] - clean[i])[m], "#C44E52")]:
        f, p = welch(y - y.mean(), fs=assay.rate_hz, nperseg=512)
        ax.loglog(f[1:], p[1:], label=lab, color=c)
    fast = SCENARIOS["fast binder (KD 10 nM)"]
    ax.axvline(0.05, color=COLORS["fourier"], ls="--", label="Fourier cut-off 0.05 Hz")
    ax.axvline((fast.kon * fast.conc.max() + fast.koff) / (2 * np.pi), color="grey", ls=":", label="fast binder k_obs/2pi at 100 nM")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("PSD (nm^2/Hz)"); ax.set_title("Association phase power spectrum"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "02_power_spectrum.png", dpi=160); plt.close(fig)

    # Global fit on spline-smoothed data
    sm = np.vstack([denoise.smooth("spline", t, y, assay.t_assoc, assay.rate_hz) for y in noisy])
    fit = kinetics.global_fit(t, noisy, assay.conc, assay.t_assoc)
    fig, ax = plt.subplots(figsize=(8, 5))
    pal = sns.color_palette("viridis", len(assay.conc))
    for j, c in enumerate(assay.conc):
        ax.plot(t, noisy[j], color=pal[j], lw=0.4, alpha=0.5)
        ax.plot(t, simulate.langmuir_1to1(t, c, fit.kon, fit.koff, fit.rmax, assay.t_assoc), color=pal[j], lw=1.8, label=f"{c*1e9:g} nM")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Response (nm)")
    ax.set_title(f"Global 1:1 fit (raw data): kon={fit.kon:.3g} /M/s, koff={fit.koff:.3g} /s, KD={fit.kd*1e9:.2f} nM\n"
                 f"truth: kon={assay.kon:.3g}, koff={assay.koff:.3g}, KD={assay.kd*1e9:.2f} nM", fontsize=9)
    ax.legend(fontsize=8, title="analyte")
    fig.tight_layout(); fig.savefig(FIG / "03_global_fit.png", dpi=160); plt.close(fig)
    return fit


def plot_benchmark(agg: pd.DataFrame, reps: int):
    order = denoise.METHODS
    fig, axes = plt.subplots(len(SCENARIOS), 3, figsize=(15, 4.2 * len(SCENARIOS)))
    for r, scen in enumerate(SCENARIOS):
        a = agg[agg.scenario == scen]
        for metric, ax, lab in [("rmse", axes[r, 0], "RMSE vs truth (nm)"), ("kd_mae", axes[r, 1], "mean |KD error|, global fit (%)"),
                                ("kon_deriv_median_abs", axes[r, 2], "median |kon error|, dR/dt analysis (%)")]:
            for mth in order:
                s = a[a.method == mth]
                ax.plot(s.noise_sd, s[metric], marker="o", color=COLORS[mth], label=mth)
            ax.set_xticks(NOISE_SD); ax.set_xticklabels([str(x) for x in NOISE_SD], fontsize=8)
            ax.set_xlabel("white-noise SD (nm)"); ax.set_ylabel(lab); ax.set_title(scen, fontsize=10)
            if metric != "rmse":
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Monte Carlo benchmark ({reps} replicates per cell; 6 concentrations, 5 Hz, 300 s + 600 s)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "04_benchmark.png", dpi=160); plt.close(fig)



def main(reps: int):
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    sns.set_theme(style="ticks", context="notebook")
    example_fit = example_figures()
    jobs = list(product(SCENARIOS, NOISE_SD, range(reps)))
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(one_rep, jobs, chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "benchmark_replicates.csv", index=False)
    agg = (df.assign(abs_kd=df.kd_err.abs(), abs_kon_deriv=df.kon_deriv_err.abs())
             .groupby(["scenario", "noise_sd", "method"])
             .agg(rmse=("rmse", "mean"), rmse_early=("rmse_early", "mean"),
                  kd_bias=("kd_err", "mean"), kd_mae=("abs_kd", "mean"), kd_sd=("kd_err", "std"),
                  kon_deriv_bias=("kon_deriv_err", "mean"), kon_deriv_median_abs=("abs_kon_deriv", "median"))
             .round(4).reset_index())
    agg.to_csv(RES / "benchmark_summary.csv", index=False)

    plot_benchmark(agg, reps)

    summary = {"reps": reps, "noise_sd": NOISE_SD, "example_raw_global_fit": example_fit.__dict__,
               "table": agg.to_dict(orient="records")}
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return agg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--plot-only", action="store_true", help="redraw figure 4 from results/benchmark_summary.csv")
    a = ap.parse_args()
    if a.plot_only:
        sns.set_theme(style="ticks", context="notebook")
        agg = pd.read_csv(RES / "benchmark_summary.csv"); plot_benchmark(agg, json.loads((RES / "summary.json").read_text())["reps"])
    else:
        agg = main(a.reps)
    pd.set_option("display.width", 200)
    print(agg.to_string(index=False))
