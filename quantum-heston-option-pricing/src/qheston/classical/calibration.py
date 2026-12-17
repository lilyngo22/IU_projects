"""
Rigorous SPX Option Chain Preprocessing & Joint Volatility-Surface Heston Calibration.

Addresses every flaw identified in the legacy v1 (2024) calibration pipeline:
1. Calendar day-count convention: T = dte / 365.0 (fixing v1's dte / 252 trading-day distortion).
2. Per-date risk-free rate mapping (fixing v1's hardcoded data.iloc[0] bug).
3. Arbitrage filtering: rejects quotes violating static call bounds C > max(S*exp(-qT) - K*exp(-rT), 0).
4. Joint multi-maturity volatility-surface calibration per quote_day (eliminating single-slice
   overparameterization that caused v0 ~ 1e-7 and kappa > 1000 in v1).
5. Global-to-local hybrid optimization (Differential Evolution / Multi-Start + Trust-Region
   Reflective least_squares) with Vega-weighted / inverse-spread weighting and Feller diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares

from qheston.classical.heston_cf import (
    HestonParams,
    bs_implied_vol,
    bs_vega,
    heston_cos_price,
)

# Daily US 5-Year Treasury Yield (^FVX, %) for December 2023 (matching original thesis data source)
DEC_2023_RFR_PCT: dict[str, float] = {
    "2023-12-01": 4.1560,
    "2023-12-04": 4.2380,
    "2023-12-05": 4.1370,
    "2023-12-06": 4.1210,
    "2023-12-07": 4.1100,
    "2023-12-08": 4.2550,
    "2023-12-11": 4.2510,
    "2023-12-12": 4.2270,
    "2023-12-13": 4.0030,
    "2023-12-14": 3.9100,
    "2023-12-15": 3.9300,
    "2023-12-18": 3.9480,
    "2023-12-19": 3.9330,
    "2023-12-20": 3.8740,
    "2023-12-21": 3.8820,
    "2023-12-22": 3.8790,
    "2023-12-25": 3.8790,
    "2023-12-26": 3.8750,
    "2023-12-27": 3.7950,
    "2023-12-28": 3.8470,
    "2023-12-29": 3.8400,
}


@dataclass(frozen=True)
class SurfaceCalibrationResult:
    """Result of joint multi-maturity Heston volatility surface calibration for one quote day."""

    quote_day: str
    params: HestonParams
    n_options: int
    n_maturities: int
    price_mae: float
    price_rmse: float
    iv_mae_bps: float
    iv_rmse_bps: float
    feller_ratio: float
    success: bool
    nfev: int


def load_and_clean_spx_data(
    csv_path: str | Path,
    min_dte: int = 7,
    max_dte: int = 252,
    min_volume: int = 5,
    moneyness_bounds: tuple[float, float] = (0.85, 1.15),
    max_rel_spread: float = 0.25,
    dividend_yield: float = 0.0,
) -> pd.DataFrame:
    """Load raw optionsDX SPX call chain and apply quantitative-finance no-arbitrage & liquidity filters.

    Args:
        csv_path: Path to SPX_500_raw_data.csv.
        min_dte: Minimum calendar days to expiration (filters noisy ultra-short 0DTE/weekly gamma spikes).
        max_dte: Maximum calendar days to expiration.
        min_volume: Minimum daily traded volume.
        moneyness_bounds: Allowed range for K / S0 (e.g., 0.85 to 1.15 covers liquid smile & skew).
        max_rel_spread: Maximum allowed (ask - bid) / mid relative bid-ask spread.
        dividend_yield: Continuous dividend yield q (default 0.0 when using ^FVX net carry).

    Returns:
        Cleaned DataFrame with columns:
          quote_day, expire_day, dte, T, S0, K, bid, ask, mid, spread, volume,
          r, q, market_iv, moneyness, log_moneyness.
    """
    df = pd.read_csv(csv_path)
    df["quote_day"] = df["quote_day"].astype(str).str.strip()
    df["expire_day"] = df["expire_day"].astype(str).str.strip()

    numeric_cols = ["dte", "last_price", "implied_vol", "volume", "bid", "ask", "mid", "strike_price"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["dte", "last_price", "bid", "ask", "strike_price", "volume"]).copy()
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["spread"] = df["ask"] - df["bid"]

    # Map daily risk-free rate per quote_day (fixing legacy v1 hardcoded iloc[0] bug)
    df["r"] = df["quote_day"].map(DEC_2023_RFR_PCT) / 100.0
    df = df.dropna(subset=["r"]).copy()
    df["q"] = float(dividend_yield)

    # Calendar-day time to maturity (fixing legacy v1 dte/252 bug)
    df["T"] = df["dte"] / 365.0
    df["S0"] = df["last_price"]
    df["K"] = df["strike_price"]
    df["moneyness"] = df["K"] / df["S0"]
    df["log_moneyness"] = np.log(df["K"] / df["S0"])

    # Liquidity and maturity filters
    mask = (
        (df["dte"] >= min_dte)
        & (df["dte"] <= max_dte)
        & (df["volume"] >= min_volume)
        & (df["bid"] > 0.25)
        & (df["spread"] > 0.0)
        & ((df["spread"] / np.maximum(df["mid"], 1e-6)) <= max_rel_spread)
        & (df["moneyness"] >= moneyness_bounds[0])
        & (df["moneyness"] <= moneyness_bounds[1])
    )
    df = df.loc[mask].copy()

    # Static no-arbitrage lower bound filter: C > max(S0*e^{-qT} - K*e^{-rT}, 0)
    intrinsic = np.maximum(
        df["S0"] * np.exp(-df["q"] * df["T"]) - df["K"] * np.exp(-df["r"] * df["T"]),
        0.0,
    )
    df = df.loc[df["mid"] > intrinsic + 0.05].copy()

    # Compute exact Black-Scholes implied volatility consistent with (T=dte/365, r, q)
    ivs = [
        bs_implied_vol(p, s, k, t, r, q=q)
        for p, s, k, t, r, q in zip(
            df["mid"].values,
            df["S0"].values,
            df["K"].values,
            df["T"].values,
            df["r"].values,
            df["q"].values,
        )
    ]
    df["market_iv"] = np.array(ivs, dtype=np.float64)
    df = df.dropna(subset=["market_iv"]).copy()
    df = df.loc[(df["market_iv"] > 0.02) & (df["market_iv"] < 1.50)].copy()

    # Compute Black-Scholes Vega for Vega-weighted calibration (approximates IV-space objective cleanly)
    df["bs_vega"] = bs_vega(
        df["S0"].values,
        df["K"].values,
        df["T"].values,
        df["r"].values,
        df["market_iv"].values,
        q=df["q"].values,
    )
    df = df.loc[df["bs_vega"] > 1.0].copy()

    cols = [
        "quote_day",
        "expire_day",
        "dte",
        "T",
        "S0",
        "K",
        "bid",
        "ask",
        "mid",
        "spread",
        "volume",
        "r",
        "q",
        "market_iv",
        "bs_vega",
        "moneyness",
        "log_moneyness",
    ]
    return df[cols].sort_values(["quote_day", "T", "K"]).reset_index(drop=True)


def calibrate_heston_surface(
    day_df: pd.DataFrame,
    weighting: Literal["vega", "spread", "equal"] = "vega",
    enforce_feller_penalty: float = 0.0,
    use_global_init: bool = True,
    n_cos: int = 128,
    seed: int = 42,
) -> SurfaceCalibrationResult:
    """Calibrate a single consistent 5-parameter Heston model jointly across an entire daily option surface.

    Parameter vector: x = [kappa, theta, sigma, rho, v0]
    Bounds (economically & numerically well-posed for SPX):
        kappa in [0.1, 15.0]
        theta in [0.0025, 0.25]   (long-run vol 5%..50%)
        sigma in [0.05, 2.50]     (vol-of-vol)
        rho   in [-0.98, -0.05]   (equity leverage effect, or [-0.98, 0.5] general)
        v0    in [0.0025, 0.25]   (spot vol 5%..50%)

    Weighting:
        "vega": w_i = 1 / max(Vega_i, 10.0), first-order equivalent to Implied Volatility MSE!
        "spread": w_i = 1 / max(spread_i, 0.1)
        "equal": w_i = 1.0
    """
    quote_day = str(day_df["quote_day"].iloc[0])
    S0 = float(day_df["S0"].iloc[0])
    r = float(day_df["r"].iloc[0])
    q = float(day_df["q"].iloc[0])

    # Pre-group by maturity T so COS characteristic function is evaluated once per maturity slice
    slices = []
    for T_val, grp in day_df.groupby("T", sort=True):
        K_arr = grp["K"].values.astype(np.float64)
        mid_arr = grp["mid"].values.astype(np.float64)
        spread_arr = grp["spread"].values.astype(np.float64)
        vega_arr = grp["bs_vega"].values.astype(np.float64)
        iv_arr = grp["market_iv"].values.astype(np.float64)
        if weighting == "vega":
            w_arr = 1.0 / np.maximum(vega_arr, 25.0)
        elif weighting == "spread":
            w_arr = 1.0 / np.maximum(spread_arr, 0.20)
        else:
            w_arr = np.ones_like(mid_arr)
        slices.append((float(T_val), K_arr, mid_arr, w_arr, iv_arr))

    lower = np.array([0.10, 0.0025, 0.05, -0.98, 0.0025], dtype=np.float64)
    upper = np.array([15.0, 0.2500, 2.50, 0.50, 0.2500], dtype=np.float64)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = HestonParams(
            kappa=float(x[0]),
            theta=float(x[1]),
            sigma=float(x[2]),
            rho=float(x[3]),
            v0=float(x[4]),
            r=r,
            q=q,
        )
        res_list = []
        for T_val, K_arr, mid_arr, w_arr, _ in slices:
            model_prices = heston_cos_price(S0, K_arr, T_val, p, payoff="call", N=n_cos, L=10.0)
            res_list.append(w_arr * (model_prices - mid_arr))
        r_vec = np.concatenate(res_list)
        if enforce_feller_penalty > 0.0:
            deficit = max(0.0, p.sigma**2 - 2.0 * p.kappa * p.theta)
            r_vec = np.append(r_vec, enforce_feller_penalty * deficit)
        return r_vec

    # Estimate ATM variance for smart initial guess
    atm_mask = np.abs(day_df["moneyness"].values - 1.0) < 0.03
    atm_iv = (
        float(np.median(day_df.loc[atm_mask, "market_iv"]))
        if np.any(atm_mask)
        else float(np.median(day_df["market_iv"]))
    )
    v_init = float(np.clip(atm_iv**2, 0.004, 0.20))

    candidates = [
        np.array([3.0, max(v_init * 1.25, 0.015), 0.70, -0.75, v_init], dtype=np.float64),
        np.array([1.5, max(v_init * 1.50, 0.025), 0.50, -0.65, v_init], dtype=np.float64),
        np.array([6.0, max(v_init * 1.15, 0.020), 1.10, -0.80, v_init], dtype=np.float64),
    ]
    if use_global_init:
        rng = np.random.default_rng(seed)
        # Stratified multi-start over economically relevant Heston parameter box
        # (kappa, theta, sigma, rho, v0)
        lo_sample = np.array([0.4, max(0.005, 0.4 * v_init), 0.20, -0.95, max(0.004, 0.5 * v_init)])
        hi_sample = np.array([10.0, min(0.12, 3.0 * v_init + 0.03), 1.80, -0.20, min(0.10, 2.0 * v_init + 0.01)])
        rand_pts = rng.uniform(lo_sample, hi_sample, size=(32, 5))
        candidates.extend([pt for pt in rand_pts])

    # Evaluate all multi-start candidates and polish the best 2 with Trust-Region Reflective
    scored = []
    for cand in candidates:
        c_clipped = np.clip(cand, lower + 1e-6, upper - 1e-6)
        loss = float(np.mean(residuals(c_clipped) ** 2))
        scored.append((loss, c_clipped))
    scored.sort(key=lambda item: item[0])

    best_lsq = None
    for _, x0 in scored[:2]:
        lsq_try = least_squares(
            residuals,
            x0=x0,
            bounds=(lower, upper),
            method="trf",
            ftol=1e-7,
            xtol=1e-7,
            max_nfev=120,
        )
        if best_lsq is None or lsq_try.cost < best_lsq.cost:
            best_lsq = lsq_try
    lsq = best_lsq

    best_params = HestonParams(
        kappa=float(lsq.x[0]),
        theta=float(lsq.x[1]),
        sigma=float(lsq.x[2]),
        rho=float(lsq.x[3]),
        v0=float(lsq.x[4]),
        r=r,
        q=q,
    )

    # Evaluate final accuracy in both price ($) and Implied Volatility (bps)
    all_price_err = []
    all_iv_err = []
    for T_val, K_arr, mid_arr, _, iv_arr in slices:
        mod_p = heston_cos_price(S0, K_arr, T_val, best_params, payoff="call", N=256, L=12.0)
        all_price_err.append(mod_p - mid_arr)
        mod_ivs = np.array(
            [bs_implied_vol(float(mp), S0, float(k), T_val, r, q=q) for mp, k in zip(mod_p, K_arr)]
        )
        valid = np.isfinite(mod_ivs) & np.isfinite(iv_arr)
        if np.any(valid):
            all_iv_err.append(mod_ivs[valid] - iv_arr[valid])

    price_err = np.concatenate(all_price_err)
    iv_err = np.concatenate(all_iv_err) if all_iv_err else np.array([np.nan])

    return SurfaceCalibrationResult(
        quote_day=quote_day,
        params=best_params,
        n_options=int(len(day_df)),
        n_maturities=int(len(slices)),
        price_mae=float(np.mean(np.abs(price_err))),
        price_rmse=float(np.sqrt(np.mean(price_err**2))),
        iv_mae_bps=float(np.nanmean(np.abs(iv_err)) * 1e4),
        iv_rmse_bps=float(np.sqrt(np.nanmean(iv_err**2)) * 1e4),
        feller_ratio=best_params.feller_ratio,
        success=bool(lsq.success),
        nfev=int(lsq.nfev),
    )


def calibrate_all_surfaces(
    cleaned_df: pd.DataFrame,
    weighting: Literal["vega", "spread", "equal"] = "vega",
    enforce_feller_penalty: float = 0.0,
    use_global_init: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrate Heston volatility surfaces across all quote days in the cleaned SPX dataset.

    Returns:
        params_df: One row per quote_day with calibrated parameters and fit diagnostics.
        enriched_df: Option-level DataFrame joined with calibrated Heston parameters and COS prices.
    """
    records = []
    enriched_parts = []

    for idx, (qday, grp) in enumerate(cleaned_df.groupby("quote_day", sort=True)):
        res = calibrate_heston_surface(
            grp,
            weighting=weighting,
            enforce_feller_penalty=enforce_feller_penalty,
            use_global_init=use_global_init,
            seed=seed + idx,
        )
        p = res.params
        records.append(
            {
                "quote_day": res.quote_day,
                "S0": float(grp["S0"].iloc[0]),
                "r": p.r,
                "q": p.q,
                "kappa": p.kappa,
                "theta": p.theta,
                "sigma": p.sigma,
                "rho": p.rho,
                "v0": p.v0,
                "spot_vol_pct": np.sqrt(p.v0) * 100.0,
                "long_run_vol_pct": np.sqrt(p.theta) * 100.0,
                "feller_ratio": res.feller_ratio,
                "n_options": res.n_options,
                "n_maturities": res.n_maturities,
                "price_mae": res.price_mae,
                "price_rmse": res.price_rmse,
                "iv_mae_bps": res.iv_mae_bps,
                "iv_rmse_bps": res.iv_rmse_bps,
                "success": res.success,
            }
        )

        # Compute exact Heston-COS price per contract
        grp_copy = grp.copy()
        grp_copy["kappa"] = p.kappa
        grp_copy["theta"] = p.theta
        grp_copy["sigma"] = p.sigma
        grp_copy["rho"] = p.rho
        grp_copy["v0"] = p.v0
        cos_prices = np.empty(len(grp_copy), dtype=np.float64)
        for T_val, sub_idx in grp_copy.groupby("T").groups.items():
            sub = grp_copy.loc[sub_idx]
            cos_prices[grp_copy.index.get_indexer(sub_idx)] = heston_cos_price(
                float(sub["S0"].iloc[0]),
                sub["K"].values,
                float(T_val),
                p,
                payoff="call",
                N=256,
                L=12.0,
            )
        grp_copy["heston_cos_price"] = cos_prices
        grp_copy["heston_cos_error"] = grp_copy["heston_cos_price"] - grp_copy["mid"]
        enriched_parts.append(grp_copy)

    params_df = pd.DataFrame(records)
    enriched_df = pd.concat(enriched_parts, ignore_index=True)
    return params_df, enriched_df
