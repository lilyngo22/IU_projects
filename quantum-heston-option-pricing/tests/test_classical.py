"""Unit tests for classical Heston pricing (COS, Lewis, BS-IV, Andersen QE & Euler MC)."""

import numpy as np
import pytest

from qheston.classical.heston_cf import (
    HestonParams,
    bs_call_price,
    bs_implied_vol,
    heston_characteristic_function,
    heston_cos_density,
    heston_cos_price,
    heston_lewis_price,
)
from qheston.classical.monte_carlo import (
    simulate_heston_asian_mc,
    simulate_heston_euler_mc,
    simulate_heston_qe_mc,
)


@pytest.fixture
def spx_like_params() -> HestonParams:
    """Typical SPX calibrated Heston parameters (Feller violated: 2*2.5*0.025 = 0.125 < 0.64)."""
    return HestonParams(kappa=2.5, theta=0.025, sigma=0.80, rho=-0.75, v0=0.02, r=0.04, q=0.014)


def test_characteristic_function_normalization_and_martingale(spx_like_params: HestonParams) -> None:
    T = 0.5
    phi0 = heston_characteristic_function(0.0, T, spx_like_params)
    assert abs(phi0 - 1.0) < 1e-13

    # Risk-neutral martingale condition: E[S_T / S_0] = phi_T(-i) = exp((r - q) * T)
    phi_minus_i = heston_characteristic_function(-1j, T, spx_like_params)
    expected = np.exp((spx_like_params.r - spx_like_params.q) * T)
    assert abs(phi_minus_i - expected) < 1e-12


@pytest.mark.parametrize("K", [4200.0, 4500.0, 4600.0, 4900.0])
@pytest.mark.parametrize("payoff", ["call", "put"])
def test_cos_matches_lewis_quadrature(
    spx_like_params: HestonParams, K: float, payoff: str
) -> None:
    S0, T = 4600.0, 0.25
    c_cos = heston_cos_price(S0, K, T, spx_like_params, payoff=payoff, N=1024, L=12.0)
    c_lewis = heston_lewis_price(S0, K, T, spx_like_params, payoff=payoff)
    assert abs(c_cos - c_lewis) < 1e-7


def test_put_call_parity(spx_like_params: HestonParams) -> None:
    S0, T = 4600.0, 0.5
    strikes = np.array([4300.0, 4600.0, 4900.0])
    calls = heston_cos_price(S0, strikes, T, spx_like_params, payoff="call")
    puts = heston_cos_price(S0, strikes, T, spx_like_params, payoff="put")
    parity_rhs = S0 * np.exp(-spx_like_params.q * T) - strikes * np.exp(-spx_like_params.r * T)
    assert np.max(np.abs((calls - puts) - parity_rhs)) < 1e-8


def test_black_scholes_limit() -> None:
    vol = 0.18
    p = HestonParams(kappa=2.0, theta=vol**2, sigma=1e-6, rho=-0.5, v0=vol**2, r=0.04, q=0.01)
    S0, K, T = 4600.0, 4650.0, 0.5
    c_hest = heston_cos_price(S0, K, T, p, payoff="call")
    c_bs = float(bs_call_price(S0, K, T, p.r, vol, q=p.q))
    assert abs(c_hest - c_bs) < 1e-5


def test_bs_implied_vol_roundtrip() -> None:
    S0, K, T, r, q, true_vol = 4600.0, 4700.0, 0.25, 0.04, 0.01, 0.165
    price = float(bs_call_price(S0, K, T, r, true_vol, q=q))
    recovered = bs_implied_vol(price, S0, K, T, r, q=q)
    assert abs(recovered - true_vol) < 1e-7


def test_cos_density_convergence(spx_like_params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25
    exact = heston_cos_price(S0, K, T, spx_like_params, payoff="call")
    errors = []
    for n in [4, 6, 8]:
        y_grid, probs, _ = heston_cos_density(T, spx_like_params, num_qubits=n, L=6.0)
        assert abs(np.sum(probs) - 1.0) < 1e-12
        assert np.all(probs >= 0.0)
        disc_price = np.exp(-spx_like_params.r * T) * float(
            np.sum(probs * np.maximum(S0 * np.exp(y_grid) - K, 0.0))
        )
        errors.append(abs(disc_price - exact))
    # Error must decay monotonically as qubit resolution increases
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.35


def test_andersen_qe_and_euler_mc_match_exact(spx_like_params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25
    exact = heston_cos_price(S0, K, T, spx_like_params, payoff="call")

    qe = simulate_heston_qe_mc(S0, K, T, spx_like_params, n_paths=60_000, n_steps=32, seed=7)
    assert abs(qe.price - exact) < 3.5 * qe.std_error + 0.3

    eu = simulate_heston_euler_mc(S0, K, T, spx_like_params, n_paths=60_000, n_steps=64, seed=7)
    assert abs(eu.price - exact) < 3.5 * eu.std_error + 1.0

    # Arithmetic Asian call must be strictly cheaper than European call for same strike/maturity
    asian = simulate_heston_asian_mc(
        S0, K, T, spx_like_params, monitoring_dates=2, substeps_per_date=16, n_paths=40_000, seed=7
    )
    assert 0.0 < asian.price < exact
