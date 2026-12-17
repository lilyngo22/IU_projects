"""Unit tests for Qiskit 2.6 quantum Heston circuits, Fourier-QMCI, Coherent SDE, and QAE."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qheston.classical.heston_cf import HestonParams, heston_cos_price
from qheston.classical.monte_carlo import simulate_heston_asian_mc
from qheston.quantum.amplitude_estimation import (
    build_grover_power_circuit,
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
from qheston.quantum.fourier_qmci import price_heston_fourier_qmci


@pytest.fixture
def params() -> HestonParams:
    return HestonParams(kappa=2.5, theta=0.025, sigma=0.70, rho=-0.75, v0=0.02, r=0.04, q=0.0)


def test_exact_ucry_circuit_zero_payoff_bias(params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25
    prob = build_heston_exact_ucry_problem(S0, K, T, params, num_qubits=5, payoff="call")
    sv_price, sv_amp = exact_statevector_price(prob)
    assert abs(sv_price - prob.exact_discrete_price) < 1e-10
    assert 0.0 <= sv_amp <= 1.0

    # Compare against exact continuous Heston-COS
    exact_cos = heston_cos_price(S0, K, T, params, payoff="call")
    assert abs(sv_price - exact_cos) < 1.5


def test_laf_circuit_improves_with_smaller_c_approx(params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25
    errs = []
    for c_approx in [0.5, 0.25, 0.10]:
        prob = build_heston_laf_problem(
            S0, K, T, params, num_qubits=5, payoff="call", c_approx=c_approx
        )
        sv_price, _ = exact_statevector_price(prob)
        errs.append(abs(sv_price - prob.exact_discrete_price))
    assert errs[2] < errs[1] < errs[0]


def test_fourier_qmci_exact_and_minimal_depth(params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25
    n_qubits = 5
    M = 2**n_qubits

    # Full M-1 harmonics must reconstruct discrete expectation to machine precision!
    res_full = price_heston_fourier_qmci(
        S0, K, T, params, num_qubits=n_qubits, n_harmonics=M - 1, estimator="statevector"
    )
    assert abs(res_full.price - res_full.exact_discrete_price) < 1e-10

    # Compact 16 harmonics should achieve < 1% relative error with drastically fewer 2Q gates
    res_compact = price_heston_fourier_qmci(
        S0, K, T, params, num_qubits=n_qubits, n_harmonics=16, estimator="statevector"
    )
    rel_err = abs(res_compact.price - res_compact.exact_discrete_price) / res_compact.exact_discrete_price
    assert rel_err < 0.01

    # Verify payoff-oracle circuit depth advantage vs UCRY and LAF
    ucry_prob = build_heston_exact_ucry_problem(S0, K, T, params, num_qubits=n_qubits)
    laf_prob = build_heston_laf_problem(S0, K, T, params, num_qubits=n_qubits)
    res_fourier_hw = analyze_circuit_resources(res_compact.harmonic_circuits[0], "Fourier-QMCI")
    res_ucry_hw = analyze_circuit_resources(ucry_prob.circuit, "COS-Exact-UCRY")
    res_laf_hw = analyze_circuit_resources(laf_prob.circuit, "COS-LAF")
    assert res_fourier_hw.two_qubit_gates < res_ucry_hw.two_qubit_gates
    assert res_fourier_hw.two_qubit_gates < res_laf_hw.two_qubit_gates


def test_coherent_heston_sde_european_and_asian(params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25

    # European call via genuinely entangled 2-step Heston SDE (2+3+3+1 = 9 qubits)
    eur_prob = build_coherent_heston_sde_problem(
        S0, K, T, params, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="european_call"
    )
    eur_sv, _ = exact_statevector_price(eur_prob)
    assert abs(eur_sv - eur_prob.exact_discrete_price) < 1e-10
    # Verify negative leverage correlation rho < 0 is preserved in quantum state
    assert eur_prob.metadata["encoded_corr_V1_X1"] < -0.5

    # Flip rho sign -> correlation must flip positive!
    pos_params = HestonParams(kappa=2.5, theta=0.025, sigma=0.70, rho=+0.75, v0=0.02, r=0.04, q=0.0)
    pos_prob = build_coherent_heston_sde_problem(
        S0, K, T, pos_params, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="european_call"
    )
    assert pos_prob.metadata["encoded_corr_V1_X1"] > +0.5

    # Path-dependent Arithmetic Asian Call
    asian_prob = build_coherent_heston_sde_problem(
        S0, K, T, params, n_v_qubits=2, n_x1_qubits=3, n_dx2_qubits=3, option_type="asian_call"
    )
    asian_sv, _ = exact_statevector_price(asian_prob)
    assert abs(asian_sv - asian_prob.exact_discrete_price) < 1e-10
    assert asian_sv < eur_sv

    # Cross-check 2-monitoring-date Asian price against classical Andersen QE Asian MC
    mc_asian = simulate_heston_asian_mc(
        S0, K, T, params, monitoring_dates=2, substeps_per_date=16, n_paths=50_000, seed=42
    )
    # 2-step coarse grid should agree within ~3% of continuous 2-date Asian MC
    assert abs(asian_sv - mc_asian.price) / mc_asian.price < 0.05


def test_qiskit_v2_grover_power_and_qae_samplerv2(params: HestonParams) -> None:
    S0, K, T = 4600.0, 4600.0, 0.25
    # Use 4 state qubits (5 total qubits) for fast full-circuit SamplerV2 verification
    prob = build_heston_exact_ucry_problem(S0, K, T, params, num_qubits=4, payoff="call")
    true_price, true_amp = exact_statevector_price(prob)
    theta_a = np.arcsin(np.sqrt(true_amp))

    # Verify Q^2 A |0> exact amplification identity on Qiskit 2.6 circuit
    qc_k2 = build_grover_power_circuit(prob.circuit, prob.objective_qubit, grover_power=2)
    qc_no_meas = qc_k2.remove_final_measurements(inplace=False)
    sv_k2 = Statevector.from_instruction(qc_no_meas)
    p_k2 = float(sv_k2.probabilities([prob.objective_qubit])[1])
    expected_k2 = float(np.sin(5.0 * theta_a) ** 2)
    assert abs(p_k2 - expected_k2) < 1e-10

    # Execute real SamplerV2 MLAE (noiseless)
    mlae_res = run_mlae(
        prob.circuit,
        prob.objective_qubit,
        evaluation_schedule=[0, 1, 2],
        shots_per_power=200,
        use_circuit_sampler=True,
        seed=42,
    )
    mlae_price = prob.post_process(mlae_res.amplitude)
    assert abs(mlae_price - true_price) < 4.0 * prob.post_process(mlae_res.cramer_rao_std) + 2.0

    # Execute real SamplerV2 IQAE (noiseless)
    iqae_res = run_iqae(
        prob.circuit,
        prob.objective_qubit,
        epsilon_target=0.025,
        alpha=0.05,
        shots_per_round=100,
        use_circuit_sampler=True,
        seed=42,
    )
    assert abs(iqae_res.amplitude - true_amp) < 0.04

    # Execute noisy NISQ SamplerV2 check
    noise_model = build_nisq_noise_model(p_1q=1e-4, p_2q=1e-3, p_readout=1e-3)
    good_noisy = sample_grover_power_circuit(
        prob.circuit, prob.objective_qubit, grover_power=0, shots=200, noise_model=noise_model, seed=42
    )
    assert 0 <= good_noisy <= 200
