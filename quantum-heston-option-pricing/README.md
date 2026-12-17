# Quantum versus Classical: A Study of Heston Model in Option Pricing

> **Undergraduate Graduation Thesis** — Bachelor of Science in Applied Mathematics (Specialization in Financial Engineering and Risk Management), Department of Mathematics, **International University – VNU-HCM** (July 2024).  
> **Author:** Ngo Thien My · **Supervisor:** Assoc. Prof. Tran Vu Khanh, PhD

## Overview

This graduation thesis designs and evaluates a **quantum circuit for pricing European call options under the Heston stochastic volatility model** (Euler discretization + Iterative Quantum Amplitude Estimation), benchmarked against classical **Heston-FFT** calibration on real S&P 500 (SPX) market option chains.

## Dataset

- **Source:** Daily End-of-Day S&P 500 Index (**SPX**) European call option chains from [optionsDX](https://www.optionsdx.com/product/spx-option-chain/) (**Dec 1 – Dec 30, 2023**), paired with US 5-Year Treasury Yield (`^FVX`) as the risk-free rate.
- **Preprocessing:** Removed zero-spread, zero-volume, zero-DTE, and >252-DTE contracts; filtered strikes and mid-prices within $\pm 1\sigma$ of daily reference levels and enforced a minimum group liquidity of 120 options — yielding **184 calibrated `(quote_day, expire_day)` groups** (30,445 calibrated rows) and **18,828 cleaned contracts** for quantum pricing evaluation.

## Methodology

1. **Classical Calibration — Heston-FFT** ([`Heston Calibration.ipynb`](./Heston%20Calibration.ipynb))
   - Calibrates the 5 Heston parameters $(\rho, \sigma, \theta, \kappa, v_0)$ to SPX market mid-prices via Fast Fourier Transform (FFT) pricing and nonlinear least squares.
2. **Quantum Option Pricing — 7-Qubit Qiskit Circuit + IQAE** ([`Quantum modeling.ipynb`](./Quantum%20modeling.ipynb))
   - Encodes a two-step Euler discretization of the Heston dynamics on **7 qubits** (`NormalDistribution` on 2 qubits for volatility $v$, `LogNormalDistribution` on 2 and 3 qubits for asset prices $S_1, S_2$).
   - Encodes the European call payoff $\max(S_2 - K, 0)$ via `LinearAmplitudeFunction` and estimates expected payoffs with **Iterative Quantum Amplitude Estimation (IQAE)** ($\epsilon = 0.02$, $\alpha = 0.05$).

## Key Results

Evaluated against market mid-prices across the cleaned December 2023 SPX dataset (18,827 quantum evaluations, ~2h 14m simulation runtime):

| Metric | Quantum Heston Model (7-Qubit IQAE) |
| --- | :---: |
| **MAE** | `20.2330` |
| **RMSE** | `29.0282` |

*Main error drivers identified in the thesis:* coarse 2-step Euler discretization under qubit constraints, state-preparation/truncation bounds, and current simulator/library limitations.

## Contents

```text
quantum-heston-option-pricing/
├── Heston Calibration.ipynb          # Classical Heston-FFT calibration on SPX Dec 2023 data
├── Quantum modeling.ipynb            # 7-qubit Qiskit Heston circuit & IQAE pricing evaluation
└── data/
    ├── SPX_500_raw_data.csv          # Raw Dec 2023 SPX option chain (177,774 rows)
    ├── Calibration Results.csv       # Calibrated Heston parameters (30,445 rows)
    └── Quantum Modeling Results.csv  # Quantum circuit option price outputs (18,827 rows)
```

## Requirements

```bash
pip install numpy pandas scipy matplotlib tqdm qiskit qiskit_aer qiskit_finance qiskit_algorithms qiskit_optimization
```
