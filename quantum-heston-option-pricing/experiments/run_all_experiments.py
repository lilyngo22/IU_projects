"""
Full PhD-Grade Experimental Benchmark Suite: Quantum vs. Classical Heston Option Pricing.

Executes all 6 scientific studies on real December 2023 S&P 500 (SPX) option chains using
Qiskit 2.6+ & Aer 0.18+ (Primitives V2), exporting reproducible CSV/JSON results to `results/`
and publication-grade 300-DPI figures to `figures/`.

Run:
    python3 experiments/run_all_experiments.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from qheston.classical.calibration import calibrate_all_surfaces, load_and_clean_spx_data
from qheston.classical.heston_cf import (
    HestonParams,
    bs_implied_vol,
    heston_cos_density,
    heston_cos_price,
)
from qheston.classical.monte_carlo import (
    simulate_heston_asian_mc,
    simulate_heston_qe_mc,
)
from qheston.quantum.amplitude_estimation import (
    build_nisq_noise_model,
    run_iqae,
    run_mlae,
    sample_grover_power_circuit,
)
from qheston.quantum.circuits import (
    analyze_circuit_resources,
    build_heston_exact_ucry_problem,
    build_heston_laf_problem,
    exact_statevector_price,
)
from qheston.quantum.coherent_sde import build_coherent_heston_sde_problem
from qheston.quantum.fourier_qmci import (
    build_fourier_harmonic_circuit,
    dct2_payoff_coefficients,
    price_heston_fourier_qmci,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "SPX_500_raw_data.csv"
LEGACY_DIR = ROOT / "legacy_v1_thesis_2024"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication matplotlib style
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def run_exp1_calibration() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Experiment 1: Joint Multi-Maturity Volatility Surface Calibration vs. Legacy v1 Audit."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: Joint Volatility-Surface Heston Calibration (SPX Dec 2023)")
    print("=" * 72)
    t0 = time.perf_counter()

    cleaned = load_and_clean_spx_data(
        DATA_PATH,
        min_dte=14,
        max_dte=180,
        min_volume=5,
        moneyness_bounds=(0.88, 1.12),
        max_rel_spread=0.20,
        dividend_yield=0.0,
    )
    print(
        f"Cleaned SPX dataset: {len(cleaned):,} liquid no-arbitrage contracts "
        f"across {cleaned['quote_day'].nunique()} trading days."
    )

    params_df, enriched_df = calibrate_all_surfaces(
        cleaned,
        weighting="vega",
        enforce_feller_penalty=0.0,
        use_global_init=True,
        seed=42,
    )
    params_df.to_csv(RESULTS_DIR / "calibrated_surfaces_v2.csv", index=False)
    enriched_df.to_csv(RESULTS_DIR / "spx_calibrated_options_v2.csv", index=False)

    # Audit Legacy v1 calibration & quantum results for direct comparison
    v1_cal = pd.read_csv(LEGACY_DIR / "Calibration Results.csv")
    v1_qm = pd.read_csv(LEGACY_DIR / "Quantum Modeling Results.csv")
    v1_filt = pd.concat(
        [
            g[(g["mid"] >= g["mid"].mean() - g["mid"].std()) & (g["mid"] <= g["mid"].mean() + g["mid"].std())]
            for _, g in v1_cal.groupby("quote_day")
        ]
    )
    y_true_v1 = v1_filt["mid"].values[: len(v1_qm)]
    y_pred_v1 = v1_qm.iloc[:, 0].values
    valid_v1 = ~np.isnan(y_pred_v1)

    v1_audit = {
        "v1_total_calibrated_groups": int(v1_cal.groupby(["quote_day", "expire_day"]).ngroups),
        "v1_degenerate_v0_lt_1e3_pct": float((v1_cal["v0"] < 1e-3).mean() * 100.0),
        "v1_kappa_max": float(v1_cal["kappa"].max()),
        "v1_sigma_max": float(v1_cal["sigma"].max()),
        "v1_feller_violated_pct": float((2 * v1_cal["kappa"] * v1_cal["theta"] / v1_cal["sigma"] ** 2 < 1.0).mean() * 100.0),
        "v1_quantum_n_total": int(len(y_pred_v1)),
        "v1_quantum_nan_count": int(np.isnan(y_pred_v1).sum()),
        "v1_quantum_mae": float(np.mean(np.abs(y_true_v1[valid_v1] - y_pred_v1[valid_v1]))),
        "v1_quantum_rmse": float(np.sqrt(np.mean((y_true_v1[valid_v1] - y_pred_v1[valid_v1]) ** 2))),
    }

    v2_summary = {
        "v2_n_trading_days": int(len(params_df)),
        "v2_n_options": int(len(enriched_df)),
        "v2_degenerate_v0_lt_1e3_pct": float((params_df["v0"] < 1e-3).mean() * 100.0),
        "v2_mean_price_mae": float(np.mean(np.abs(enriched_df["heston_cos_error"]))),
        "v2_mean_price_rmse": float(np.sqrt(np.mean(enriched_df["heston_cos_error"] ** 2))),
        "v2_mean_iv_mae_bps": float(params_df["iv_mae_bps"].mean()),
        "v2_mean_iv_rmse_bps": float(params_df["iv_rmse_bps"].mean()),
        "v2_mean_spot_vol_pct": float(params_df["spot_vol_pct"].mean()),
        "v2_mean_rho": float(params_df["rho"].mean()),
        "v2_mean_kappa": float(params_df["kappa"].mean()),
        "v2_mean_sigma": float(params_df["sigma"].mean()),
        "elapsed_sec": float(time.perf_counter() - t0),
    }

    print(
        f"v2 Joint Surface Calibration done in {v2_summary['elapsed_sec']:.1f}s | "
        f"Price MAE=${v2_summary['v2_mean_price_mae']:.3f}, RMSE=${v2_summary['v2_mean_price_rmse']:.3f}, "
        f"IV-RMSE={v2_summary['v2_mean_iv_rmse_bps']:.1f} bps | "
        f"Degenerate v0<1e-3: {v2_summary['v2_degenerate_v0_lt_1e3_pct']:.1f}% (vs v1: {v1_audit['v1_degenerate_v0_lt_1e3_pct']:.1f}%)"
    )

    # --- Figure 1: IV Smile Fit + Parameter Stability Across Dec 2023 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel A: 2023-12-01 IV smile across 4 representative maturities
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
        ax.scatter(
            sub["moneyness"],
            sub["market_iv"] * 100.0,
            color=color,
            s=18,
            alpha=0.7,
            label=f"Market ({int(dte_val)}d)",
        )
        ax.plot(sub["moneyness"], mod_ivs, color=color, lw=2.0)

    ax.set_xlabel("Moneyness ($K / S_0$)")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title("(a) SPX Implied Volatility Smile: Joint Heston-COS Fit (2023-12-01)")
    ax.legend(frameon=True, ncol=2, loc="upper right")

    # Panel B: Daily parameter evolution (v2 joint surface vs v1 daily median spot vol)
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

    return params_df, enriched_df, {"v1_audit": v1_audit, "v2_calibration": v2_summary}


def run_exp2_spx_pricing_benchmark(
    params_df: pd.DataFrame,
    enriched_df: pd.DataFrame,
    v1_audit: dict,
) -> dict:
    """Experiment 2: Stratified Real-Market SPX Benchmark across Classical & Quantum Architectures."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Full Real-Market SPX Option Pricing Benchmark")
    print("=" * 72)
    t0 = time.perf_counter()

    # Select stratified benchmark across all 20 trading days (6/day = 120 contracts spanning moneyness & maturity)
    sample_parts = []
    for _, grp in enriched_df.groupby("quote_day"):
        n_pick = min(6, len(grp))
        idx = np.linspace(0, len(grp) - 1, n_pick, dtype=int)
        sample_parts.append(grp.iloc[idx])
    bench_df = pd.concat(sample_parts, ignore_index=True)
    print(f"Benchmarking {len(bench_df)} stratified Dec 2023 SPX contracts across 7 pricing engines...")

    rows = []
    for idx, row in bench_df.iterrows():
        S0 = float(row["S0"])
        K = float(row["K"])
        T = float(row["T"])
        mid = float(row["mid"])
        p = HestonParams(
            kappa=float(row["kappa"]),
            theta=float(row["theta"]),
            sigma=float(row["sigma"]),
            rho=float(row["rho"]),
            v0=float(row["v0"]),
            r=float(row["r"]),
            q=float(row["q"]),
        )
        p_cos = float(row["heston_cos_price"])

        # 1. Classical Andersen QE Monte Carlo (50,000 antithetic paths)
        mc_res = simulate_heston_qe_mc(S0, K, T, p, n_paths=50_000, n_steps=32, seed=100 + idx)

        # 2. Quantum COS-Exact-UCRY (n = 7 qubits -> 128 states, zero payoff bias)
        ucry_prob = build_heston_exact_ucry_problem(S0, K, T, p, num_qubits=7, payoff="call", L=6.0)
        p_ucry_sv, _ = exact_statevector_price(ucry_prob)

        # 3. Quantum COS-Exact-UCRY + IQAE (Grinko et al. 2021, eps=0.005)
        iqae_res = run_iqae(
            ucry_prob.circuit,
            ucry_prob.objective_qubit,
            epsilon_target=0.005,
            alpha=0.05,
            shots_per_round=100,
            use_circuit_sampler=False,
            seed=200 + idx,
        )
        p_ucry_iqae = ucry_prob.post_process(iqae_res.amplitude)

        # 4. Quantum COS-LAF (Qiskit 2.6 LinearAmplitudeFunctionGate, n=6, c_approx=0.25)
        laf_prob = build_heston_laf_problem(S0, K, T, p, num_qubits=6, payoff="call", c_approx=0.25, L=6.0)
        p_laf_sv, _ = exact_statevector_price(laf_prob)

        # 5. Quantum Fourier-QMCI (Herbert 2022 + DCT-II, n=6, M=16 harmonics)
        fq_res = price_heston_fourier_qmci(
            S0, K, T, p, num_qubits=6, n_harmonics=16, payoff="call", L=6.0, estimator="statevector"
        )

        # 6. Coherent 2-Step Quantum Heston SDE (Exact CIR + Broadie-Kaya + Martingale, 9 qubits)
        sde_prob = build_coherent_heston_sde_problem(
            S0, K, T, p, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="european_call"
        )
        p_sde_sv, _ = exact_statevector_price(sde_prob)

        rows.append(
            {
                "quote_day": row["quote_day"],
                "expire_day": row["expire_day"],
                "dte": row["dte"],
                "S0": S0,
                "K": K,
                "moneyness": row["moneyness"],
                "mid": mid,
                "heston_cos": p_cos,
                "classical_qe_mc": mc_res.price,
                "quantum_ucry_sv": p_ucry_sv,
                "quantum_ucry_iqae": p_ucry_iqae,
                "quantum_ucry_iqae_queries": iqae_res.oracle_queries,
                "quantum_laf_sv": p_laf_sv,
                "quantum_fourier_qmci_sv": fq_res.price,
                "quantum_coherent_sde_sv": p_sde_sv,
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "spx_pricing_benchmark_v2.csv", index=False)

    methods = {
        "Classical Heston-COS (Exact)": "heston_cos",
        "Classical Andersen QE-MC (50k)": "classical_qe_mc",
        "Quantum COS-Exact-UCRY (7q SV)": "quantum_ucry_sv",
        "Quantum COS-Exact-UCRY + IQAE": "quantum_ucry_iqae",
        "Quantum COS-LAF (6q, c=0.25)": "quantum_laf_sv",
        "Quantum Fourier-QMCI (6q, M=16)": "quantum_fourier_qmci_sv",
        "Quantum Coherent 2-Step SDE (9q)": "quantum_coherent_sde_sv",
    }

    metrics = {}
    print(f"\n{'Method':<36} | {'MAE vs Mkt':>10} | {'RMSE vs Mkt':>11} | {'MAE vs COS':>10} | {'RMSE vs COS':>11}")
    print("-" * 92)
    for label, col in methods.items():
        err_mkt = res_df[col].values - res_df["mid"].values
        err_cos = res_df[col].values - res_df["heston_cos"].values
        m = {
            "mae_vs_market": float(np.mean(np.abs(err_mkt))),
            "rmse_vs_market": float(np.sqrt(np.mean(err_mkt**2))),
            "mae_vs_cos": float(np.mean(np.abs(err_cos))),
            "rmse_vs_cos": float(np.sqrt(np.mean(err_cos**2))),
        }
        metrics[label] = m
        print(
            f"{label:<36} | ${m['mae_vs_market']:>9.3f} | ${m['rmse_vs_market']:>10.3f} | "
            f"${m['mae_vs_cos']:>9.3f} | ${m['rmse_vs_cos']:>10.3f}"
        )

    print(
        f"{'Legacy v1 Thesis (7q Broken)':<36} | ${v1_audit['v1_quantum_mae']:>9.3f} | "
        f"${v1_audit['v1_quantum_rmse']:>10.3f} | {'N/A':>10} | {'N/A':>11}"
    )
    print(f"Benchmark completed in {time.perf_counter() - t0:.1f}s.")

    # --- Figure 2: SPX Quantum vs Classical Pricing Performance & Legacy v1 Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Parity scatter (Quantum COS-UCRY + IQAE vs Market Mid)
    ax = axes[0]
    ax.scatter(res_df["mid"], res_df["quantum_ucry_iqae"], s=18, alpha=0.65, color="#1f77b4", label="Quantum COS-UCRY + IQAE")
    lim = [0, max(res_df["mid"].max(), res_df["quantum_ucry_iqae"].max()) * 1.03]
    ax.plot(lim, lim, "k--", lw=1.3, label="Perfect Parity ($y = x$)")
    ax.set_xlabel("Market Mid-Price ($)")
    ax.set_ylabel("Quantum Heston Price ($)")
    ax.set_title("(a) Quantum IQAE vs. SPX Market Prices")
    ax.legend(frameon=True)

    # Panel B: Pricing Error vs Exact Heston-COS across Moneyness
    ax2 = axes[1]
    ax2.scatter(
        res_df["moneyness"],
        res_df["quantum_ucry_sv"] - res_df["heston_cos"],
        s=16, alpha=0.7, color="#1f77b4", label="COS-Exact-UCRY (7q)"
    )
    ax2.scatter(
        res_df["moneyness"],
        res_df["quantum_fourier_qmci_sv"] - res_df["heston_cos"],
        s=16, alpha=0.65, marker="^", color="#2ca02c", label="Fourier-QMCI (6q, M=16)"
    )
    ax2.scatter(
        res_df["moneyness"],
        res_df["quantum_laf_sv"] - res_df["heston_cos"],
        s=16, alpha=0.55, marker="s", color="#ff7f0e", label="COS-LAF (6q, c=0.25)"
    )
    ax2.axhline(0.0, color="k", lw=1.0, ls="--")
    ax2.set_xlabel("Moneyness ($K / S_0$)")
    ax2.set_ylabel("Quantum Price $-$ Exact Heston-COS ($)")
    ax2.set_title("(b) Quantum Approximation Residual vs. Moneyness")
    ax2.legend(frameon=True, fontsize=8.5)

    # Panel C: Bar chart comparing Market RMSE across v1 vs v2 architectures
    ax3 = axes[2]
    bar_labels = [
        "Legacy v1\n(2024 Thesis)",
        "v2 Coherent\n2-Step SDE",
        "v2 COS-LAF\n(c=0.25)",
        "v2 Fourier\nQMCI (M=16)",
        "v2 COS-UCRY\n+ IQAE",
        "Classical\nHeston-COS",
    ]
    bar_rmses = [
        v1_audit["v1_quantum_rmse"],
        metrics["Quantum Coherent 2-Step SDE (9q)"]["rmse_vs_market"],
        metrics["Quantum COS-LAF (6q, c=0.25)"]["rmse_vs_market"],
        metrics["Quantum Fourier-QMCI (6q, M=16)"]["rmse_vs_market"],
        metrics["Quantum COS-Exact-UCRY + IQAE"]["rmse_vs_market"],
        metrics["Classical Heston-COS (Exact)"]["rmse_vs_market"],
    ]
    bar_colors = ["#d62728", "#9467bd", "#ff7f0e", "#2ca02c", "#1f77b4", "#4d4d4d"]
    bars = ax3.bar(range(len(bar_labels)), bar_rmses, color=bar_colors, edgecolor="black", linewidth=0.6)
    ax3.set_xticks(range(len(bar_labels)))
    ax3.set_xticklabels(bar_labels, fontsize=8.5)
    ax3.set_ylabel("RMSE vs. SPX Market Mid-Price ($)")
    ax3.set_title("(c) End-to-End Accuracy: Legacy v1 vs. PhD v2")
    for bar, val in zip(bars, bar_rmses):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, val + 0.4, f"${val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_quantum_vs_classical_spx_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    return metrics


def run_exp3_error_decomposition(params_df: pd.DataFrame) -> dict:
    """Experiment 3: Systematic Error Decomposition (Qubit Resolution, Truncation L, Payoff Encoding)."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 3: Systematic Error Decomposition Study")
    print("=" * 72)

    p0_row = params_df[params_df["quote_day"] == "2023-12-01"].iloc[0]
    S0 = float(p0_row["S0"])
    K = round(S0 / 5.0) * 5.0  # ATM strike (~4595)
    T = 60.0 / 365.0
    p = HestonParams(
        kappa=float(p0_row["kappa"]),
        theta=float(p0_row["theta"]),
        sigma=float(p0_row["sigma"]),
        rho=float(p0_row["rho"]),
        v0=float(p0_row["v0"]),
        r=float(p0_row["r"]),
        q=float(p0_row["q"]),
    )
    exact_cos = heston_cos_price(S0, K, T, p, payoff="call")

    # Part A: Qubit resolution n in {3..8} x truncation L in {4, 5, 6, 7}
    disc_rows = []
    for L in [4.0, 5.0, 6.0, 7.0]:
        for n in [3, 4, 5, 6, 7, 8]:
            prob = build_heston_exact_ucry_problem(S0, K, T, p, num_qubits=n, L=L)
            sv_p, _ = exact_statevector_price(prob)
            disc_rows.append(
                {
                    "study": "discretization",
                    "n_qubits": n,
                    "L": L,
                    "price": sv_p,
                    "abs_err": abs(sv_p - exact_cos),
                    "rel_err_pct": 100.0 * abs(sv_p - exact_cos) / exact_cos,
                }
            )
    disc_df = pd.DataFrame(disc_rows)

    # Part B: Payoff encoding error (UCRY vs LAF(c_approx) vs Fourier-QMCI(M)) on fixed n=6, L=6
    enc_rows = []
    prob_ucry = build_heston_exact_ucry_problem(S0, K, T, p, num_qubits=6, L=6.0)
    sv_ucry, _ = exact_statevector_price(prob_ucry)
    enc_rows.append(
        {
            "encoder": "Exact-UCRY",
            "param": 0.0,
            "payoff_bias": abs(sv_ucry - prob_ucry.exact_discrete_price),
            "total_err_vs_cos": abs(sv_ucry - exact_cos),
        }
    )
    for c_approx in [0.50, 0.35, 0.25, 0.15, 0.10, 0.05]:
        prob_laf = build_heston_laf_problem(S0, K, T, p, num_qubits=6, c_approx=c_approx, L=6.0)
        sv_laf, _ = exact_statevector_price(prob_laf)
        enc_rows.append(
            {
                "encoder": "LAF",
                "param": c_approx,
                "payoff_bias": abs(sv_laf - prob_laf.exact_discrete_price),
                "total_err_vs_cos": abs(sv_laf - exact_cos),
            }
        )
    for M_harm in [4, 6, 8, 12, 16, 24, 32, 48, 63]:
        fq = price_heston_fourier_qmci(S0, K, T, p, num_qubits=6, n_harmonics=M_harm, L=6.0, estimator="statevector")
        enc_rows.append(
            {
                "encoder": "Fourier-QMCI",
                "param": float(M_harm),
                "payoff_bias": fq.harmonic_truncation_error,
                "total_err_vs_cos": abs(fq.price - exact_cos),
            }
        )
    enc_df = pd.DataFrame(enc_rows)

    disc_df.to_csv(RESULTS_DIR / "error_decomposition_discretization.csv", index=False)
    enc_df.to_csv(RESULTS_DIR / "error_decomposition_encoding.csv", index=False)

    # --- Figure 3: Error Decomposition ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    ax = axes[0]
    for L_val, grp in disc_df.groupby("L"):
        ax.semilogy(grp["n_qubits"], grp["abs_err"], "o-", lw=2.0, label=f"Truncation $L={L_val:.0f}\\sigma$")
    ax.set_xlabel("State Qubits $n$ ($2^n$ Grid Points)")
    ax.set_ylabel("Absolute Pricing Error vs. Exact Heston-COS ($)")
    ax.set_title("(a) Spatial Discretization vs. Tail-Truncation Tradeoff")
    ax.set_xticks([3, 4, 5, 6, 7, 8])
    ax.legend(frameon=True)

    ax2 = axes[1]
    fq_sub = enc_df[enc_df["encoder"] == "Fourier-QMCI"]
    laf_sub = enc_df[enc_df["encoder"] == "LAF"]
    ax2.loglog(fq_sub["param"], np.maximum(fq_sub["payoff_bias"], 1e-13), "o-", color="#2ca02c", lw=2.2, label="Fourier-QMCI (DCT-II Harmonics $M$)")
    # Reference O(M^-2) slope
    m_ref = np.array([4.0, 32.0])
    c_ref = fq_sub.iloc[0]["payoff_bias"] * (m_ref[0] ** 2)
    ax2.loglog(m_ref, c_ref / (m_ref**2), "k--", lw=1.2, alpha=0.7, label=r"Theoretical $\mathcal{O}(M^{-2})$ Decay")

    # Annotate LAF c_approx=0.25 and Exact-UCRY reference lines
    laf_025 = float(laf_sub[laf_sub["param"] == 0.25]["payoff_bias"].iloc[0])
    ax2.axhline(laf_025, color="#ff7f0e", ls="-.", lw=1.8, label=f"LAF ($c_{{\\mathrm{{approx}}}}=0.25$) Bias = ${laf_025:.2f}")
    ax2.axhline(1e-12, color="#1f77b4", ls=":", lw=2.0, label="Exact-UCRY Bias ($<10^{-12}$, Zero Bias)")
    ax2.set_xlabel("Number of Fourier Harmonics $M$ ($n=6$ Qubits)")
    ax2.set_ylabel("Payoff Encoding Bias ($)")
    ax2.set_title("(b) Payoff Encoding Bias: Fourier-QMCI vs. LAF vs. UCRY")
    ax2.legend(frameon=True, fontsize=8.8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_error_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    print(
        f"Error Decomposition complete | n=7, L=6 disc err=${disc_df[(disc_df['n_qubits']==7)&(disc_df['L']==6)]['abs_err'].iloc[0]:.4f} | "
        f"LAF(0.25) bias=${laf_025:.4f} | Fourier(M=24) bias=${float(fq_sub[fq_sub['param']==24]['payoff_bias'].iloc[0]):.4f}"
    )
    return {
        "n7_L6_disc_error": float(disc_df[(disc_df["n_qubits"] == 7) & (disc_df["L"] == 6)]["abs_err"].iloc[0]),
        "laf_c025_bias": laf_025,
        "fourier_m24_bias": float(fq_sub[fq_sub["param"] == 24]["payoff_bias"].iloc[0]),
    }


def run_exp4_quadratic_speedup(params_df: pd.DataFrame) -> dict:
    """Experiment 4: Empirical Proof of Quadratic Quantum Speedup O(1/eps) vs O(1/eps^2)."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 4: Empirical Quadratic Speedup (IQAE & MLAE vs. Classical MC)")
    print("=" * 72)

    p0_row = params_df[params_df["quote_day"] == "2023-12-01"].iloc[0]
    S0 = float(p0_row["S0"])
    K = round(S0 / 5.0) * 5.0
    T = 60.0 / 365.0
    p = HestonParams(
        kappa=float(p0_row["kappa"]),
        theta=float(p0_row["theta"]),
        sigma=float(p0_row["sigma"]),
        rho=float(p0_row["rho"]),
        v0=float(p0_row["v0"]),
        r=float(p0_row["r"]),
        q=float(p0_row["q"]),
    )

    prob = build_heston_exact_ucry_problem(S0, K, T, p, num_qubits=6, L=6.0)
    true_disc_price, true_amp = exact_statevector_price(prob)
    exact_cos = heston_cos_price(S0, K, T, p, payoff="call")
    n_trials = 25

    records = []

    # 1. Classical Monte Carlo (Standard & Antithetic QE) across sample budgets
    mc_budgets = [200, 500, 1000, 2500, 5000, 10_000, 25_000, 50_000]
    for n_paths in mc_budgets:
        errs_std, errs_anti = [], []
        for tr in range(n_trials):
            r_std = simulate_heston_qe_mc(S0, K, T, p, n_paths=n_paths, n_steps=32, antithetic=False, seed=1000 + tr * 31 + n_paths)
            r_anti = simulate_heston_qe_mc(S0, K, T, p, n_paths=n_paths, n_steps=32, antithetic=True, seed=2000 + tr * 31 + n_paths)
            errs_std.append(r_std.price - exact_cos)
            errs_anti.append(r_anti.price - exact_cos)
        records.append({"method": "Classical MC (Standard)", "queries": float(n_paths), "rmse": float(np.sqrt(np.mean(np.square(errs_std))))})
        records.append({"method": "Classical MC (Antithetic QE)", "queries": float(n_paths), "rmse": float(np.sqrt(np.mean(np.square(errs_anti))))})

    # 2. MLAE (Suzuki et al. 2020) across exponential Grover schedules + exact Cramér-Rao Bound
    mlae_schedules = [
        [0],
        [0, 1],
        [0, 1, 2],
        [0, 1, 2, 4],
        [0, 1, 2, 4, 8],
        [0, 1, 2, 4, 8, 16],
        [0, 1, 2, 4, 8, 16, 32],
        [0, 1, 2, 4, 8, 16, 32, 64],
    ]
    for sched in mlae_schedules:
        errs_mlae, queries_list, cr_stds = [], [], []
        for tr in range(n_trials):
            res = run_mlae(
                prob.circuit,
                prob.objective_qubit,
                evaluation_schedule=sched,
                shots_per_power=100,
                use_circuit_sampler=False,
                seed=3000 + tr * 17 + len(sched),
            )
            est_p = prob.post_process(res.amplitude)
            errs_mlae.append(est_p - true_disc_price)
            queries_list.append(res.oracle_queries)
            cr_stds.append(prob.post_process(res.cramer_rao_std))
        records.append(
            {
                "method": "MLAE (Suzuki 2020)",
                "queries": float(np.mean(queries_list)),
                "rmse": float(np.sqrt(np.mean(np.square(errs_mlae)))),
                "cramer_rao_price_std": float(np.mean(cr_stds)),
            }
        )

    # 3. IQAE (Grinko et al. 2021) across target precisions
    for eps in [0.05, 0.025, 0.012, 0.006, 0.003, 0.0015, 0.0008]:
        errs_iqae, queries_list = [], []
        for tr in range(n_trials):
            res = run_iqae(
                prob.circuit,
                prob.objective_qubit,
                epsilon_target=eps,
                alpha=0.05,
                shots_per_round=100,
                use_circuit_sampler=False,
                seed=4000 + tr * 23 + int(eps * 1e5),
            )
            est_p = prob.post_process(res.amplitude)
            errs_iqae.append(est_p - true_disc_price)
            queries_list.append(res.oracle_queries)
        records.append(
            {
                "method": "IQAE (Grinko 2021)",
                "queries": float(np.mean(queries_list)),
                "rmse": float(np.sqrt(np.mean(np.square(errs_iqae)))),
            }
        )

    scale_df = pd.DataFrame(records)
    scale_df.to_csv(RESULTS_DIR / "scaling_speedup.csv", index=False)

    # Fit log-log convergence slopes: log(RMSE) = a + slope * log(N)
    slopes = {}
    for m_name, grp in scale_df.groupby("method"):
        # Fit over asymptotic regime (exclude single-step k=0 point for MLAE slope fit)
        sub = grp.sort_values("queries")
        if "MLAE" in m_name:
            sub = sub.iloc[1:]
        coeff = np.polyfit(np.log10(sub["queries"]), np.log10(sub["rmse"]), 1)
        slopes[m_name] = float(coeff[0])
        print(f"Empirical convergence slope | {m_name:<30}: N^({coeff[0]:.3f})")

    # --- Figure 4: Log-Log Quadratic Speedup Proof ---
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    styles = {
        "Classical MC (Standard)": ("s-", "#d62728"),
        "Classical MC (Antithetic QE)": ("D--", "#ff7f0e"),
        "IQAE (Grinko 2021)": ("o-", "#1f77b4"),
        "MLAE (Suzuki 2020)": ("^-", "#2ca02c"),
    }
    for m_name, (fmt, col) in styles.items():
        sub = scale_df[scale_df["method"] == m_name].sort_values("queries")
        ax.loglog(
            sub["queries"],
            sub["rmse"],
            fmt,
            color=col,
            lw=2.2,
            ms=6.5,
            label=f"{m_name}  [slope = {slopes[m_name]:.2f}]",
        )

    # Plot theoretical Cramér-Rao Bound for MLAE
    mlae_sub = scale_df[scale_df["method"] == "MLAE (Suzuki 2020)"].sort_values("queries")
    ax.loglog(
        mlae_sub["queries"],
        mlae_sub["cramer_rao_price_std"],
        "k:",
        lw=2.0,
        label="MLAE Theoretical Cramér–Rao Lower Bound",
    )

    # Reference guidelines O(N^-0.5) and O(N^-1)
    q_ref = np.array([300.0, 50_000.0])
    ax.loglog(q_ref, 180.0 * (q_ref ** -0.5), color="gray", ls="--", alpha=0.45, lw=1.2, label=r"Reference $\mathcal{O}(N^{-1/2})$ & $\mathcal{O}(N^{-1})$")
    ax.loglog(q_ref, 500.0 * (q_ref ** -1.0), color="gray", ls="--", alpha=0.45, lw=1.2)

    ax.set_xlabel("Total Oracle Queries $N_{\\mathrm{oracle}}$ (Quantum) / Sample Paths $N$ (Classical MC)")
    ax.set_ylabel("Pricing Estimation RMSE ($)")
    ax.set_title("Empirical Verification of Quadratic Quantum Speedup (SPX Heston ATM Call, 25 Trials)")
    ax.legend(frameon=True, loc="lower left")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_quadratic_speedup_scaling.png", bbox_inches="tight")
    plt.close(fig)

    return slopes


def run_exp5_asian_exotic(params_df: pd.DataFrame) -> pd.DataFrame:
    """Experiment 5: Path-Dependent Exotic Benchmark (Heston Arithmetic Asian Call via Coherent SDE)."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 5: Path-Dependent Arithmetic Asian Option via Coherent Quantum Heston SDE")
    print("=" * 72)

    p0_row = params_df[params_df["quote_day"] == "2023-12-01"].iloc[0]
    S0 = float(p0_row["S0"])
    T = 90.0 / 365.0
    p = HestonParams(
        kappa=float(p0_row["kappa"]),
        theta=float(p0_row["theta"]),
        sigma=float(p0_row["sigma"]),
        rho=float(p0_row["rho"]),
        v0=float(p0_row["v0"]),
        r=float(p0_row["r"]),
        q=float(p0_row["q"]),
    )

    strikes = np.array([4350.0, 4450.0, 4525.0, 4600.0, 4675.0, 4750.0, 4850.0])
    rows = []
    for idx, K in enumerate(strikes):
        eur_cos = heston_cos_price(S0, float(K), T, p, payoff="call")
        asian_mc = simulate_heston_asian_mc(
            S0, float(K), T, p, monitoring_dates=2, substeps_per_date=16, n_paths=150_000, seed=500 + idx
        )
        # Coherent 9-qubit (2+3+3+1) Quantum Heston SDE for Asian Call
        asian_q = build_coherent_heston_sde_problem(
            S0, float(K), T, p, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="asian_call"
        )
        asian_sv, _ = exact_statevector_price(asian_q)

        # Also run IQAE on the coherent Asian circuit
        iqae_a = run_iqae(
            asian_q.circuit,
            asian_q.objective_qubit,
            epsilon_target=0.005,
            alpha=0.05,
            shots_per_round=100,
            use_circuit_sampler=False,
            seed=600 + idx,
        )
        asian_iqae = asian_q.post_process(iqae_a.amplitude)

        eur_q = build_coherent_heston_sde_problem(
            S0, float(K), T, p, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="european_call"
        )
        eur_sv, _ = exact_statevector_price(eur_q)

        rows.append(
            {
                "K": float(K),
                "moneyness": float(K / S0),
                "european_cos": eur_cos,
                "european_coherent_q_sv": eur_sv,
                "asian_mc_ref": asian_mc.price,
                "asian_mc_se": asian_mc.std_error,
                "asian_coherent_q_sv": asian_sv,
                "asian_coherent_q_iqae": asian_iqae,
                "encoded_corr_V1_X1": asian_q.metadata["encoded_corr_V1_X1"],
            }
        )

    asian_df = pd.DataFrame(rows)
    asian_df.to_csv(RESULTS_DIR / "asian_exotic_benchmark.csv", index=False)
    print(asian_df[["K", "european_cos", "asian_mc_ref", "asian_coherent_q_sv", "asian_coherent_q_iqae"]].to_string(index=False))

    # --- Figure 6: Path-Dependent Asian Exotic + Quantum Correlation Verification ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    ax = axes[0]
    ax.plot(asian_df["K"], asian_df["european_cos"], "k--", lw=1.8, label="European Call (Exact Heston-COS)")
    ax.plot(asian_df["K"], asian_df["asian_mc_ref"], "s-", color="#d62728", lw=2.0, ms=6, label="Arithmetic Asian Call (Classical QE-MC, 150k)")
    ax.plot(asian_df["K"], asian_df["asian_coherent_q_sv"], "o-", color="#1f77b4", lw=2.0, ms=6, label="Arithmetic Asian Call (Coherent Quantum SDE, 9q SV)")
    ax.scatter(asian_df["K"], asian_df["asian_coherent_q_iqae"], marker="^", s=60, color="#2ca02c", zorder=5, label="Arithmetic Asian Call (Coherent Quantum SDE + IQAE)")
    ax.axvline(S0, color="gray", ls=":", lw=1.2, label=f"Spot $S_0={S0:.1f}$")
    ax.set_xlabel("Strike Price $K$ ($)")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("(a) Path-Dependent Heston Arithmetic Asian Call ($T=90\\mathrm{d}$)")
    ax.legend(frameon=True, fontsize=8.5)

    # Panel B: Compare COS vs Coherent SDE terminal log-return density showing negative skew (rho < 0)
    ax2 = axes[1]
    y_cos, p_cos_dens, _ = heston_cos_density(T, p, num_qubits=7, L=5.0)
    dy = y_cos[1] - y_cos[0]
    ax2.plot(S0 * np.exp(y_cos), p_cos_dens / (S0 * np.exp(y_cos) * dy), color="#1f77b4", lw=2.2, label=f"Heston COS Density ($\\rho={p.rho:.2f}$, Skewed)")

    # Compare against symmetric Black-Scholes log-normal with matched variance
    p_sym = HestonParams(kappa=p.kappa, theta=p.theta, sigma=1e-4, rho=0.0, v0=p.v0, r=p.r, q=p.q)
    y_bs, p_bs_dens, _ = heston_cos_density(T, p_sym, num_qubits=7, L=5.0, bounds=(float(y_cos[0]), float(y_cos[-1])))
    ax2.plot(S0 * np.exp(y_bs), p_bs_dens / (S0 * np.exp(y_bs) * dy), "--", color="#ff7f0e", lw=2.0, label="Constant-Vol Log-Normal ($\\sigma_{\\mathrm{vol}}=0$)")
    ax2.axvline(S0, color="gray", ls=":", lw=1.2)
    ax2.set_xlabel("Terminal Asset Price $S_T$ ($)")
    ax2.set_ylabel("Risk-Neutral Probability Density")
    ax2.set_title("(b) Quantum-Encoded Heston Leverage Skew vs. Log-Normal")
    ax2.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_asian_and_coherent_sde.png", bbox_inches="tight")
    plt.close(fig)
    return asian_df


def run_exp6_resources_and_nisq_noise(params_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment 6: IBM Heron / Clifford+T Hardware Resource Accounting & NISQ Noise Threshold Sweep."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 6: Circuit Resource Accounting (IBM Heron / FTQC) & NISQ Noise Analysis")
    print("=" * 72)

    p0_row = params_df[params_df["quote_day"] == "2023-12-01"].iloc[0]
    S0 = float(p0_row["S0"])
    K = round(S0 / 5.0) * 5.0
    T = 60.0 / 365.0
    p = HestonParams(
        kappa=float(p0_row["kappa"]),
        theta=float(p0_row["theta"]),
        sigma=float(p0_row["sigma"]),
        rho=float(p0_row["rho"]),
        v0=float(p0_row["v0"]),
        r=float(p0_row["r"]),
        q=float(p0_row["q"]),
    )

    # --- Part A: Hardware Resource Scaling vs State Qubits n in {3, 4, 5, 6, 7} ---
    res_rows = []
    for n in [3, 4, 5, 6, 7]:
        ucry_prob = build_heston_exact_ucry_problem(S0, K, T, p, num_qubits=n, L=6.0)
        laf_prob = build_heston_laf_problem(S0, K, T, p, num_qubits=n, c_approx=0.25, L=6.0)
        y_g, probs, _ = heston_cos_density(T, p, num_qubits=n, L=6.0)
        amps = np.sqrt(probs) / np.linalg.norm(np.sqrt(probs))
        fq_circ = build_fourier_harmonic_circuit(amps, num_qubits=n, harmonic_m=1)

        for label, circ in [
            ("COS-Exact-UCRY", ucry_prob.circuit),
            ("COS-LAF (c=0.25)", laf_prob.circuit),
            ("Fourier-QMCI (1 Harmonic)", fq_circ),
        ]:
            r_hw = analyze_circuit_resources(circ, method=label, optimization_level=3)
            res_rows.append(
                {
                    "n_state_qubits": n,
                    "method": r_hw.method,
                    "total_qubits": r_hw.num_qubits,
                    "transpiled_depth": r_hw.transpiled_depth,
                    "cz_gates": r_hw.two_qubit_gates,
                    "single_qubit_gates": r_hw.single_qubit_gates,
                    "estimated_t_count": r_hw.estimated_t_count,
                }
            )

    # Also log Coherent 2-Step Quantum Heston SDE (9 qubits: 2+3+3+1)
    sde_prob = build_coherent_heston_sde_problem(
        S0, K, T, p, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="asian_call"
    )
    r_sde = analyze_circuit_resources(sde_prob.circuit, method="Coherent-2Step-SDE (9q)", optimization_level=2)
    res_rows.append(
        {
            "n_state_qubits": 8,
            "method": r_sde.method,
            "total_qubits": r_sde.num_qubits,
            "transpiled_depth": r_sde.transpiled_depth,
            "cz_gates": r_sde.two_qubit_gates,
            "single_qubit_gates": r_sde.single_qubit_gates,
            "estimated_t_count": r_sde.estimated_t_count,
        }
    )

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(RESULTS_DIR / "resource_accounting.csv", index=False)
    print(res_df.to_string(index=False))

    # --- Part B: Exact Density-Matrix NISQ Noise Sweep (Qiskit Aer 0.18, n=4 state qubits) ---
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qheston.quantum.amplitude_estimation import build_grover_power_circuit

    pm_dm = generate_preset_pass_manager(
        optimization_level=2, basis_gates=["cz", "id", "rz", "sx", "x"], seed_transpiler=42
    )

    def _exact_noisy_prob(state_prep, obj_qubit: int, grover_power: int, nm) -> float:
        qc = build_grover_power_circuit(state_prep, obj_qubit, grover_power).remove_final_measurements(
            inplace=False
        )
        t_qc = pm_dm.run(qc)
        t_qc.save_density_matrix()
        sim = (
            AerSimulator(method="density_matrix", noise_model=nm)
            if nm is not None
            else AerSimulator(method="density_matrix")
        )
        dm = sim.run(t_qc).result().data(0)["density_matrix"]
        return float(dm.probabilities([obj_qubit])[1])

    n_nisq = 4
    ucry_n = build_heston_exact_ucry_problem(S0, K, T, p, num_qubits=n_nisq, L=5.0)
    laf_n = build_heston_laf_problem(S0, K, T, p, num_qubits=n_nisq, c_approx=0.25, L=5.0)
    true_ucry_p, _ = exact_statevector_price(ucry_n)
    true_laf_p, _ = exact_statevector_price(laf_n)

    y_n, probs_n, _ = heston_cos_density(T, p, num_qubits=n_nisq, L=5.0)
    S_n = S0 * np.exp(y_n)
    payoff_n = np.maximum(S_n - K, 0.0)
    disc_n = float(np.exp(-p.r * T))
    amps_n = np.sqrt(probs_n) / np.linalg.norm(np.sqrt(probs_n))
    coeffs_n = dct2_payoff_coefficients(payoff_n, n_harmonics=8)
    fq_circs = [build_fourier_harmonic_circuit(amps_n, n_nisq, m) for m in range(1, 9)]
    true_fq_p = disc_n * (
        0.5 * float(coeffs_n[0])
        + sum(
            float(coeffs_n[m]) * (1.0 - 2.0 * _exact_noisy_prob(fq_circs[m - 1], n_nisq, 0, None))
            for m in range(1, 9)
        )
    )
    a_u1_ideal = _exact_noisy_prob(ucry_n.circuit, ucry_n.objective_qubit, 1, None)

    p2q_grid = [0.0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2]
    noise_rows = []
    for p2q in p2q_grid:
        nm = None if p2q == 0.0 else build_nisq_noise_model(p_1q=p2q / 10.0, p_2q=p2q, p_readout=0.0)
        r_ro = 0.0 if p2q == 0.0 else min(2.0 * p2q, 0.05)

        def _ro(prob_val: float) -> float:
            return (1.0 - r_ro) * prob_val + r_ro * (1.0 - prob_val)

        p_u0 = ucry_n.post_process(_ro(_exact_noisy_prob(ucry_n.circuit, ucry_n.objective_qubit, 0, nm)))
        a_u1 = _ro(_exact_noisy_prob(ucry_n.circuit, ucry_n.objective_qubit, 1, nm))
        grover_k1_bias = ucry_n.post_process(abs(a_u1 - a_u1_ideal))
        p_l0 = laf_n.post_process(_ro(_exact_noisy_prob(laf_n.circuit, laf_n.objective_qubit, 0, nm)))

        exp_pay_fq = 0.5 * float(coeffs_n[0])
        for m_idx, qc_m in enumerate(fq_circs, start=1):
            a_m = _ro(_exact_noisy_prob(qc_m, n_nisq, 0, nm))
            exp_pay_fq += float(coeffs_n[m_idx]) * (1.0 - 2.0 * a_m)
        p_fq0 = max(0.0, disc_n * exp_pay_fq)

        noise_rows.append(
            {
                "p_2q": p2q,
                "ucry_k0_err": abs(p_u0 - true_ucry_p),
                "ucry_grover_k1_amp_err_usd": grover_k1_bias,
                "laf_k0_err": abs(p_l0 - true_laf_p),
                "fourier_qmci_k0_err": abs(p_fq0 - true_fq_p),
            }
        )

    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(RESULTS_DIR / "nisq_noise_sweep.csv", index=False)
    print("\nExact Density-Matrix NISQ Noise Sweep (Qiskit Aer 0.18, n=4 state qubits):")
    print(noise_df.to_string(index=False))

    return res_df, noise_df


def main() -> None:
    t_start = time.perf_counter()
    params_df, enriched_df, exp1_summary = run_exp1_calibration()
    exp2_metrics = run_exp2_spx_pricing_benchmark(params_df, enriched_df, exp1_summary["v1_audit"])
    exp3_metrics = run_exp3_error_decomposition(params_df)
    exp4_slopes = run_exp4_quadratic_speedup(params_df)
    asian_df = run_exp5_asian_exotic(params_df)
    run_exp6_resources_and_nisq_noise(params_df)

    master_summary = {
        "exp1_calibration_and_audit": exp1_summary,
        "exp2_spx_pricing_metrics": exp2_metrics,
        "exp3_error_decomposition": exp3_metrics,
        "exp4_convergence_slopes": exp4_slopes,
        "exp5_asian_atm_row": asian_df.iloc[3].to_dict(),
        "total_pipeline_seconds": float(time.perf_counter() - t_start),
    }
    (RESULTS_DIR / "summary_metrics.json").write_text(json.dumps(master_summary, indent=2))

    # Generate all 6 publication-grade figures cleanly from saved CSV/JSON outputs
    from experiments.plot_figures import plot_all

    plot_all()

    print("\n" + "=" * 72)
    print(f"ALL 6 PHD EXPERIMENTS COMPLETED SUCCESSFULLY in {master_summary['total_pipeline_seconds']:.1f}s!")
    print("=" * 72)


if __name__ == "__main__":
    main()
