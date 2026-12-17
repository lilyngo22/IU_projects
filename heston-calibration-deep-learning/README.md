# Calibration and Option Pricing of Heston Model: Empirical Analysis with Deep Learning

Undergraduate research project conducted at the **Department of Mathematics, International University – VNU-HCM** (Jan–Mar 2023) for the 8th National Student Scientific Research Competition *"Olympic Kinh tế lượng và Ứng dụng" (2023)*, advised by **Assoc. Prof. Trần Vũ Khanh**.

## Overview

This project benchmarks the **Heston stochastic volatility model** (priced via the Fourier-cosine **COS** method) against Black-Scholes on real market data, then trains an **Artificial Neural Network (Heston-ANN)** to approximate option prices and perform fast inverse calibration using **L-BFGS-B**.

## Dataset

- **Source:** Daily End-of-Day (EOD) European call option chains for the **S&P 500 Index (SPX)** across full-year **2022** (Jan 3 – Dec 30, 2022).
- **Target:** Option mid-prices (normalized by strike $V/K$ for evaluation), with risk-free rate $r = 3.5\%$.
- *Note:* Raw CSV datasets are stored externally (Google Drive) and are not tracked in this repository.

## Methodology

1. **Heston-COS Benchmark** ([`Heston model & Calibration.ipynb`](./Heston%20model%20%26%20Calibration.ipynb))
   - Prices European call options across strike vectors via the COS method ($L = 10$).
   - Calibrates all 5 Heston parameters $(\rho, \gamma, \kappa, \theta, v_0)$ directly to market mid-prices with equal weights ($1/N$, unconstrained Feller condition).
2. **Heston-ANN Pricing & Calibration** ([`ANNs for Calibrate Heston to Market.ipynb`](./ANNs%20for%20Calibrate%20Heston%20to%20Market.ipynb))
   - **Forward pass (Pricing):** 4-hidden-layer MLP (100 neurons/layer, ReLU, Glorot uniform, Nadam, batch size 1024, 100 epochs) mapping $(\rho, \kappa, \theta, \gamma, v_0, \ln(S_0/K), \tau) \to$ Heston-COS price.
   - **Backward pass (Calibration):** Freezes trained hidden layers and recovers $(\rho, \kappa, \theta, \gamma, v_0)$ from market prices via **L-BFGS-B** (10,000 rows calibrated in ~11 minutes).

## Key Results

| Task & Model | RMSE | MAE | $R^2$ |
| --- | :---: | :---: | :---: |
| **Black-Scholes** vs. Market ($V/K$) | 4.046% | 2.935% | — |
| **Heston-COS** vs. Market ($V/K$) | **0.4318%** | **0.1029%** | — |
| **Heston-ANN** (Forward Pricing) vs. Heston-COS | 5.503% | 3.326% | 0.9908 |
| **Heston-ANN + L-BFGS-B** (Calibration, $V/K$) vs. Heston-COS | **0.4817%** | **0.3357%** | 0.9783 |

## Contents

- [`Heston model & Calibration.ipynb`](./Heston%20model%20%26%20Calibration.ipynb) — Heston-COS implementation and market calibration.
- [`ANNs for Calibrate Heston to Market.ipynb`](./ANNs%20for%20Calibrate%20Heston%20to%20Market.ipynb) — MLP training, backpropagation evaluation, and L-BFGS-B calibration.

## Requirements

```bash
pip install numpy pandas scipy scikit-learn tensorflow matplotlib tqdm
```
