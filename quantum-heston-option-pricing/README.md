# Quantum versus Classical: A Study of Heston Model in Option Pricing (v2.0 PhD Research Edition)

> **Upgraded PhD-Grade Research Implementation** of the July 2024 BSc Graduation Thesis (*Department of Mathematics, International University – VNU-HCM*).  
> **Author:** Ngo Thien My · **Original Thesis Supervisor:** Assoc. Prof. Tran Vu Khanh, PhD  
> **Quantum Stack:** **Qiskit 2.6.3** + **Qiskit Aer 0.18.4** (Primitives V2 `SamplerV2` & exact `density_matrix` noise simulation)

---

## Executive Summary

This v2.0 overhaul transforms the original 2024 thesis (archived verbatim in [`legacy_v1_thesis_2024/`](./legacy_v1_thesis_2024) for transparent baseline comparison) into a mathematically rigorous, reproducible research framework (`qheston`) addressing **11 critical calibration, stochastic-calculus, and quantum-circuit defects** in v1 and benchmarking **four modern quantum option pricing architectures** on real December 2023 **S&P 500 (SPX)** option chains (18,503 arbitrage-free contracts across 20 trading days).

Read the full scientific analysis, mathematical derivations, and error/resource proofs in **[`REPORT.md`](./REPORT.md)**.

### Headline Empirical Results (Dec 2023 SPX Benchmark)

| Pricing / Calibration Engine | Market MAE | Market RMSE | MAE vs. Exact COS | IBM Heron `CZ` Gates ($n=7$) | Key Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Classical Heston-COS (v2 Joint Surface)** | **\$3.83** | **\$5.69** | \$0.00 | — | 0.0% degenerate $v_0$ (vs. 85.4% in v1) |
| **Classical Andersen QE-MC (50k paths)** | \$3.85 | \$5.82 | \$0.37 | — | Unbiased under Feller violation |
| **Quantum `COS-Exact-UCRY` (7q SV)** | **\$3.87** | **\$5.75** | **\$0.28** | 248 | Zero payoff bias; beats 50k QE-MC |
| **Quantum `Fourier-QMCI` (6q, $M=16$)** | **\$3.95** | **\$5.93** | **\$0.51** | **134** | **54× fewer `CZ` gates** & **38.8× lower NISQ bias** vs. LAF |
| **Quantum `COS-Exact-UCRY + IQAE`** | **\$4.28** | **\$6.23** | \$1.78 | 248 / oracle | **4.65× lower RMSE** than Legacy v1; empirical $N^{-0.93}$ speedup |
| **Quantum Coherent 2-Step SDE (9q)** | \$11.98 | \$18.97 | \$10.22 | 838 (9q) | Entangled CIR + Broadie–Kaya; prices **Arithmetic Asian** exotics |
| **Quantum `COS-LAF` (6q, $c_{\mathrm{approx}}=0.25$)** | \$19.47 | \$28.19 | \$18.38 | 7,228 | Exposes severe small-angle bias (\$17.43) on SPX strikes |
| *Legacy v1 Thesis (2024, Archived)* | *\$21.21* | *\$28.98* | *N/A* | *N/A* | *461 NaN failures; broken wiring & variance/vol confusion* |

- **Empirical Quadratic Speedup (25 trials):** `MLAE` scales as $N_{\mathrm{oracle}}^{-0.942}$ and `IQAE` as $N_{\mathrm{oracle}}^{-0.927}$ (tracking the Cramér–Rao lower bound), versus Classical MC $N^{-0.574}$ and Antithetic QE-MC $N^{-0.554}$.

---

## Key Figures

| Joint Surface Calibration & v1 Audit | Real-Market SPX Benchmark |
| :---: | :---: |
| ![Calibration](./figures/fig1_calibration_surface_and_audit.png) | ![Benchmark](./figures/fig2_quantum_vs_classical_spx_benchmark.png) |

| Quadratic Speedup Proof | Hardware Resources & NISQ Noise |
| :---: | :---: |
| ![Speedup](./figures/fig4_quadratic_speedup_scaling.png) | ![Resources](./figures/fig5_resources_and_nisq_noise.png) |

---

## Repository Structure

```text
quantum-heston-option-pricing/
├── REPORT.md                                    # Full PhD-level scientific paper / technical report
├── pyproject.toml                               # Installable Python package (Qiskit 2.6+, Aer 0.18+)
├── src/qheston/
│   ├── classical/
│   │   ├── heston_cf.py                         # Stabilized Albrecher-2007 CF, Fang-Oosterlee COS, Lewis quadrature, BS-IV
│   │   ├── monte_carlo.py                       # Andersen QE, Full-Truncation Euler, Path-Dependent Arithmetic Asian MC
│   │   └── calibration.py                       # SPX cleaning, no-arbitrage filtering, joint surface calibration
│   └── quantum/
│       ├── circuits.py                          # COS-Exact-UCRY, Qiskit 2.x LinearAmplitudeFunctionGate, IBM Heron/FTQC accounting
│       ├── fourier_qmci.py                      # Herbert (2022) + DCT-II minimal-depth O(n) Fourier-Series QMCI
│       ├── coherent_sde.py                      # Entangled 9-qubit Coherent Heston SDE (CIR + Broadie-Kaya + Martingale)
│       └── amplitude_estimation.py              # Native Qiskit 2.6 SamplerV2 IQAE, MLAE (Cramér-Rao), NISQ NoiseModel
├── tests/
│   ├── test_classical.py                        # Analytical CF, COS-Lewis (<1e-7), Put-Call parity, BS limit, QE-MC tests
│   └── test_quantum.py                          # Statevector exactness, Fourier-QMCI, Coherent SDE correlation, SamplerV2 QAE tests
├── experiments/
│   ├── run_all_experiments.py                   # End-to-end 6-experiment reproducible benchmark suite
│   └── plot_figures.py                          # 300-DPI publication figure generator
├── notebooks/
│   ├── 01_classical_heston_calibration.ipynb    # Executed classical calibration & v1 forensic audit walkthrough
│   └── 02_quantum_heston_pricing_qiskit2.ipynb  # Executed Qiskit 2.6 quantum architectures & benchmarks walkthrough
├── results/                                     # Reproducible CSV/JSON outputs from all 6 experiments
├── figures/                                     # 6 publication-grade 300-DPI PNG figures
├── data/
│   └── SPX_500_raw_data.csv                     # Raw Dec 2023 optionsDX SPX option chain (177,774 rows)
└── legacy_v1_thesis_2024/                       # Original July 2024 thesis notebooks & CSV outputs (archived baseline)
```

---

## Quickstart & Reproducibility

```bash
# 1. Install package and dependencies (Python 3.11+, Qiskit 2.6+, Aer 0.18+)
pip install -e ".[dev]"

# 2. Run automated mathematical & quantum verification suite (19 tests)
pytest

# 3. Reproduce all 6 PhD experiments on Dec 2023 SPX data
python3 experiments/run_all_experiments.py

# 4. Regenerate all 6 publication-grade figures
python3 experiments/plot_figures.py
```
