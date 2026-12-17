"""
Regenerate all 6 publication-grade 300-DPI figures cleanly from saved CSV/JSON results.

Run:
    python3 experiments/plot_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from qheston.classical.heston_cf import HestonParams, bs_implied_vol, heston_cos_density

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
LEGACY_DIR = ROOT / "legacy_v1_thesis_2024"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_all() -> None:
    params_df = pd.read_csv(RESULTS_DIR / "calibrated_surfaces_v2.csv")
    enriched_df = pd.read_csv(RESULTS_DIR / "spx_calibrated_options_v2.csv")
    bench_df = pd.read_csv(RESULTS_DIR / "spx_pricing_benchmark_v2.csv")
    disc_df = pd.read_csv(RESULTS_DIR / "error_decomposition_discretization.csv")
    enc_df = pd.read_csv(RESULTS_DIR / "error_decomposition_encoding.csv")
    scale_df = pd.read_csv(RESULTS_DIR / "scaling_speedup.csv")
    asian_df = pd.read_csv(RESULTS_DIR / "asian_exotic_benchmark.csv")
    res_df = pd.read_csv(RESULTS_DIR / "resource_accounting.csv")
    noise_df = pd.read_csv(RESULTS_DIR / "nisq_noise_sweep.csv")
    summary = json.loads((RESULTS_DIR / "summary_metrics.json").read_text())
    v1_cal = pd.read_csv(LEGACY_DIR / "Calibration Results.csv")

    # --- Figure 1: IV Smile & Parameter Stability ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    day0 = enriched_df[enriched_df["quote_day"] == "2023-12-01"].copy()
    p0_row = params_df[params_df["quote_day"] == "2023-12-01"].iloc[0]
    p0 = HestonParams(
        kappa=float(p0_row["kappa"]),
        theta=float(p0_row["theta"]),
        sigma=float(p0_row["sigma"]),
        rho=float(p0_row["rho"]),
        v0=float(p0_row["v0"]),
        r=float(p0_row["r"]),
        q=float(p0_row["q"]),
    )
    mat_counts = day0.groupby("dte").size()
    cand_dtes = sorted(mat_counts[mat_counts >= 20].index.tolist())
    chosen_dtes = [cand_dtes[0], cand_dtes[len(cand_dtes) // 3], cand_dtes[2 * len(cand_dtes) // 3], cand_dtes[-1]]
    palette = sns.color_palette("viridis", len(chosen_dtes))

    ax = axes[0]
    for color, dte_val in zip(palette, chosen_dtes):
        sub = day0[day0["dte"] == dte_val].sort_values("moneyness")
        mod_ivs = [
            bs_implied_vol(float(mp), float(s), float(k), float(t), p0.r, q=p0.q) * 100.0
            for mp, s, k, t in zip(sub["heston_cos_price"], sub["S0"], sub["K"], sub["T"])
        ]
        ax.scatter(sub["moneyness"], sub["market_iv"] * 100.0, color=color, s=18, alpha=0.72, label=f"Market ({int(dte_val)}d)")
        ax.plot(sub["moneyness"], mod_ivs, color=color, lw=2.0)
    ax.set_xlabel(r"Moneyness ($K / S_0$)")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title("(a) SPX Implied Volatility Smile: Joint Heston-COS Fit (2023-12-01)")
    ax.legend(frameon=True, ncol=2, loc="upper right")

    ax2 = axes[1]
    dates = pd.to_datetime(params_df["quote_day"])
    v1_daily_sv = v1_cal.groupby("quote_day")["v0"].median().apply(lambda v: np.sqrt(max(v, 0)) * 100.0)
    v1_dates = pd.to_datetime(v1_daily_sv.index)
    ax2.plot(dates, params_df["spot_vol_pct"], "o-", color="#1f77b4", lw=2.0, label=r"v2 Spot Vol $\sqrt{v_0}$ (%)")
    ax2.plot(dates, params_df["long_run_vol_pct"], "s--", color="#2ca02c", lw=1.8, label=r"v2 Long-Run Vol $\sqrt{\theta}$ (%)")
    ax2.plot(v1_dates, v1_daily_sv.values, "x:", color="#d62728", lw=1.8, label=r"Legacy v1 Median $\sqrt{v_0}$ (%) [Collapsed]")
    ax2.set_xlabel("Quote Date (Dec 2023)")
    ax2.set_ylabel("Annualized Volatility (%)")
    ax2.set_title("(b) Daily Spot & Long-Run Volatility Stability: v2 vs. Legacy v1")
    ax2.tick_params(axis="x", rotation=30)
    ax2.legend(frameon=True, loc="center right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_calibration_surface_and_audit.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: SPX Quantum vs Classical Pricing Benchmark ---
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    ax = axes[0]
    ax.scatter(bench_df["mid"], bench_df["quantum_ucry_iqae"], s=18, alpha=0.68, color="#1f77b4", label="Quantum COS-UCRY + IQAE")
    lim = [0, max(bench_df["mid"].max(), bench_df["quantum_ucry_iqae"].max()) * 1.03]
    ax.plot(lim, lim, "k--", lw=1.3, label=r"Perfect Parity ($y = x$)")
    ax.set_xlabel("SPX Market Mid-Price (USD)")
    ax.set_ylabel("Quantum Heston Price (USD)")
    ax.set_title("(a) Quantum IQAE vs. SPX Market Prices")
    ax.legend(frameon=True)

    ax2 = axes[1]
    ax2.scatter(bench_df["moneyness"], bench_df["quantum_ucry_sv"] - bench_df["heston_cos"], s=16, alpha=0.75, color="#1f77b4", label="COS-Exact-UCRY (7q)")
    ax2.scatter(bench_df["moneyness"], bench_df["quantum_fourier_qmci_sv"] - bench_df["heston_cos"], s=16, alpha=0.70, marker="^", color="#2ca02c", label="Fourier-QMCI (6q, M=16)")
    ax2.scatter(bench_df["moneyness"], bench_df["quantum_laf_sv"] - bench_df["heston_cos"], s=16, alpha=0.55, marker="s", color="#ff7f0e", label="COS-LAF (6q, c=0.25)")
    ax2.axhline(0.0, color="k", lw=1.0, ls="--")
    ax2.set_xlabel(r"Moneyness ($K / S_0$)")
    ax2.set_ylabel("Quantum Price - Exact Heston-COS (USD)")
    ax2.set_title("(b) Quantum Approximation Residual vs. Moneyness")
    ax2.legend(frameon=True, fontsize=8.8)

    ax3 = axes[2]
    m2 = summary["exp2_spx_pricing_metrics"]
    v1_rmse = summary["exp1_calibration_and_audit"]["v1_audit"]["v1_quantum_rmse"]
    bar_labels = [
        "Legacy v1\n(2024)",
        "v2 Coherent\n2-Step SDE",
        "v2 COS-LAF\n(c=0.25)",
        "v2 Fourier\nQMCI",
        "v2 COS-UCRY\n+ IQAE",
        "Classical\nHeston-COS",
    ]
    bar_rmses = [
        v1_rmse,
        m2["Quantum Coherent 2-Step SDE (9q)"]["rmse_vs_market"],
        m2["Quantum COS-LAF (6q, c=0.25)"]["rmse_vs_market"],
        m2["Quantum Fourier-QMCI (6q, M=16)"]["rmse_vs_market"],
        m2["Quantum COS-Exact-UCRY + IQAE"]["rmse_vs_market"],
        m2["Classical Heston-COS (Exact)"]["rmse_vs_market"],
    ]
    bar_colors = ["#d62728", "#9467bd", "#ff7f0e", "#2ca02c", "#1f77b4", "#4d4d4d"]
    bars = ax3.bar(range(len(bar_labels)), bar_rmses, width=0.68, color=bar_colors, edgecolor="black", linewidth=0.6)
    ax3.set_xticks(range(len(bar_labels)))
    ax3.set_xticklabels(bar_labels, fontsize=8.4)
    ax3.set_ylabel("RMSE vs. SPX Market Mid-Price (USD)")
    ax3.set_ylim(0, 32.5)
    ax3.set_title("(c) End-to-End Accuracy: Legacy v1 vs. PhD v2")
    for bar, val in zip(bars, bar_rmses):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, val + 0.5, f"${val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_quantum_vs_classical_spx_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Error Decomposition ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax = axes[0]
    for L_val, grp in disc_df.groupby("L"):
        ax.semilogy(grp["n_qubits"], grp["abs_err"], "o-", lw=2.0, label=rf"Truncation $L={L_val:.0f}\sigma$")
    ax.set_xlabel(r"State Qubits $n$ ($2^n$ Grid Points)")
    ax.set_ylabel("Absolute Pricing Error vs. Exact Heston-COS (USD)")
    ax.set_title("(a) Spatial Discretization vs. Tail-Truncation Tradeoff")
    ax.set_xticks([3, 4, 5, 6, 7, 8])
    ax.legend(frameon=True)

    ax2 = axes[1]
    fq_sub = enc_df[enc_df["encoder"] == "Fourier-QMCI"]
    laf_sub = enc_df[enc_df["encoder"] == "LAF"]
    laf_025 = float(laf_sub[laf_sub["param"] == 0.25]["payoff_bias"].iloc[0])
    ax2.loglog(fq_sub["param"], np.maximum(fq_sub["payoff_bias"], 1e-13), "o-", color="#2ca02c", lw=2.2, label="Fourier-QMCI (DCT-II Harmonics M)")
    m_ref = np.array([4.0, 32.0])
    c_ref = fq_sub.iloc[0]["payoff_bias"] * (m_ref[0] ** 2)
    ax2.loglog(m_ref, c_ref / (m_ref**2), "k--", lw=1.3, alpha=0.75, label=r"Theoretical $\mathcal{O}(M^{-2})$ Decay")
    ax2.axhline(laf_025, color="#ff7f0e", ls="-.", lw=1.9, label=f"COS-LAF (c_approx=0.25) Bias = {laf_025:.2f} USD")
    ax2.axhline(1e-12, color="#1f77b4", ls=":", lw=2.0, label=r"Exact-UCRY Bias ($<10^{-12}$, Zero Bias)")
    ax2.set_xlabel(r"Number of Fourier Harmonics $M$ ($n=6$ Qubits)")
    ax2.set_ylabel("Payoff Encoding Bias (USD)")
    ax2.set_title("(b) Payoff Encoding Bias: Fourier-QMCI vs. LAF vs. UCRY")
    ax2.legend(frameon=True, fontsize=8.8, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_error_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Quadratic Speedup ---
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    slopes = summary["exp4_convergence_slopes"]
    styles = {
        "Classical MC (Standard)": ("s-", "#d62728"),
        "Classical MC (Antithetic QE)": ("D--", "#ff7f0e"),
        "IQAE (Grinko 2021)": ("o-", "#1f77b4"),
        "MLAE (Suzuki 2020)": ("^-", "#2ca02c"),
    }
    for m_name, (fmt, col) in styles.items():
        sub = scale_df[scale_df["method"] == m_name].sort_values("queries")
        ax.loglog(sub["queries"], sub["rmse"], fmt, color=col, lw=2.2, ms=6.5, label=f"{m_name}  [slope = {slopes[m_name]:.2f}]")
    mlae_sub = scale_df[scale_df["method"] == "MLAE (Suzuki 2020)"].sort_values("queries")
    ax.loglog(mlae_sub["queries"], mlae_sub["cramer_rao_price_std"], "k:", lw=2.0, label="MLAE Theoretical Cramér-Rao Lower Bound")
    q_ref = np.array([300.0, 50_000.0])
    ax.loglog(q_ref, 180.0 * (q_ref ** -0.5), color="gray", ls="--", alpha=0.45, lw=1.2, label=r"Reference $\mathcal{O}(N^{-1/2})$ & $\mathcal{O}(N^{-1})$")
    ax.loglog(q_ref, 500.0 * (q_ref ** -1.0), color="gray", ls="--", alpha=0.45, lw=1.2)
    ax.set_xlabel(r"Total Oracle Queries $N_{\mathrm{oracle}}$ (Quantum) / Sample Paths $N$ (Classical MC)")
    ax.set_ylabel("Pricing Estimation RMSE (USD)")
    ax.set_title("Empirical Verification of Quadratic Quantum Speedup (SPX Heston ATM Call, 25 Trials)")
    ax.legend(frameon=True, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_quadratic_speedup_scaling.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: Hardware Resource Scaling & Exact Density-Matrix NISQ Noise ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax = axes[0]
    for label, fmt, col in [
        ("COS-Exact-UCRY", "o-", "#1f77b4"),
        ("COS-LAF (c=0.25)", "s-", "#ff7f0e"),
        ("Fourier-QMCI (1 Harmonic)", "^-", "#2ca02c"),
    ]:
        sub = res_df[res_df["method"] == label]
        ax.semilogy(sub["n_state_qubits"], sub["cz_gates"], fmt, color=col, lw=2.2, ms=6.5, label=label)
    ax.set_xlabel(r"State Qubits $n$ ($2^n$ Grid Points)")
    ax.set_ylabel("IBM Heron 2-Qubit CZ Gate Count (Opt. Level 3)")
    ax.set_title("(a) Hardware 2-Qubit Gate Scaling Across Quantum Architectures")
    ax.set_xticks([3, 4, 5, 6, 7])
    ax.legend(frameon=True)

    ax2 = axes[1]
    x_pos = np.arange(len(noise_df))
    x_labels = ["Ideal\n(0)", r"$10^{-4}$", r"$5{\times}10^{-4}$", r"$10^{-3}$", r"$3{\times}10^{-3}$", r"$10^{-2}$"]
    ax2.plot(x_pos, noise_df["fourier_qmci_k0_err"], "^-", color="#2ca02c", lw=2.2, ms=6.5, label=r"Fourier-QMCI ($k=0$, Shallowest)")
    ax2.plot(x_pos, noise_df["ucry_k0_err"], "o-", color="#1f77b4", lw=2.2, ms=6.5, label=r"COS-Exact-UCRY ($k=0$)")
    ax2.plot(x_pos, noise_df["ucry_grover_k1_amp_err_usd"], "D--", color="#d62728", lw=2.0, ms=6.0, label=r"COS-UCRY Grover $Q^1$ Distortion")
    ax2.plot(x_pos, noise_df["laf_k0_err"], "s-", color="#ff7f0e", lw=2.2, ms=6.5, label=r"COS-LAF ($k=0$, Comparator Ancillas)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel(r"Physical Two-Qubit Depolarizing Gate Error Rate $p_{2Q}$")
    ax2.set_ylabel("Noise-Induced Pricing Bias (USD)")
    ax2.set_title(r"(b) Exact Density-Matrix NISQ Noise Bias (Qiskit Aer 0.18, $n=4$)")
    ax2.legend(frameon=True, fontsize=8.6)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_resources_and_nisq_noise.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 6: Path-Dependent Arithmetic Asian Exotic & Skew ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    S0 = float(p0_row["S0"])
    T = 90.0 / 365.0
    ax = axes[0]
    ax.plot(asian_df["K"], asian_df["european_cos"], "k--", lw=1.8, label="European Call (Exact Heston-COS)")
    ax.plot(asian_df["K"], asian_df["asian_mc_ref"], "s-", color="#d62728", lw=2.0, ms=6, label="Arithmetic Asian Call (Classical QE-MC, 150k)")
    ax.plot(asian_df["K"], asian_df["asian_coherent_q_sv"], "o-", color="#1f77b4", lw=2.0, ms=6, label="Arithmetic Asian Call (Coherent Quantum SDE, 9q SV)")
    ax.scatter(asian_df["K"], asian_df["asian_coherent_q_iqae"], marker="^", s=60, color="#2ca02c", zorder=5, label="Arithmetic Asian Call (Coherent Quantum SDE + IQAE)")
    ax.axvline(S0, color="gray", ls=":", lw=1.2, label=rf"Spot $S_0 = {S0:.1f}$")
    ax.set_xlabel(r"Strike Price $K$ (USD)")
    ax.set_ylabel("Option Price (USD)")
    ax.set_title(r"(a) Path-Dependent Heston Arithmetic Asian Call ($T = 90\mathrm{d}$)")
    ax.legend(frameon=True, fontsize=8.5)

    ax2 = axes[1]
    y_cos, p_cos_dens, _ = heston_cos_density(T, p0, num_qubits=7, L=5.0)
    dy = y_cos[1] - y_cos[0]
    ax2.plot(S0 * np.exp(y_cos), p_cos_dens / (S0 * np.exp(y_cos) * dy), color="#1f77b4", lw=2.2, label=rf"Heston COS Density ($\rho={p0.rho:.2f}$, Skewed)")
    p_sym = HestonParams(kappa=p0.kappa, theta=p0.theta, sigma=1e-5, rho=0.0, v0=p0.v0, r=p0.r, q=p0.q)
    y_bs, p_bs_dens, _ = heston_cos_density(T, p_sym, num_qubits=7, L=5.0, bounds=(float(y_cos[0]), float(y_cos[-1])))
    ax2.plot(S0 * np.exp(y_bs), p_bs_dens / (S0 * np.exp(y_bs) * dy), "--", color="#ff7f0e", lw=2.0, label=r"Constant-Vol Log-Normal ($\sigma_{\mathrm{vol}}=0$)")
    ax2.axvline(S0, color="gray", ls=":", lw=1.2)
    ax2.set_xlabel(r"Terminal Asset Price $S_T$ (USD)")
    ax2.set_ylabel("Risk-Neutral Probability Density")
    ax2.set_title("(b) Quantum-Encoded Heston Leverage Skew vs. Log-Normal")
    ax2.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_asian_and_coherent_sde.png", bbox_inches="tight")
    plt.close(fig)
    print("All 6 publication figures regenerated cleanly!")


if __name__ == "__main__":
    plot_all()
