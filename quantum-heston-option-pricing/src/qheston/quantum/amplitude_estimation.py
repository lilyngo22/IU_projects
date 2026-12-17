"""
Modern Qiskit 2.6+ & Aer 0.18+ Quantum Amplitude Estimation Engines (Primitives V2).

Implements:
1. Iterative Quantum Amplitude Estimation (IQAE; Grinko et al., npj Quantum Information 2021)
   with exact Clopper–Pearson confidence intervals and adaptive Grover-power selection.
2. Maximum Likelihood Amplitude Estimation (MLAE; Suzuki et al., QIP 2020)
   with exponentially spaced Grover schedules, Fisher information, and Cramér–Rao bound.
3. Full Circuit-Level Execution via Qiskit Aer `SamplerV2` (ideal AND NISQ depolarizing/readout
   `NoiseModel`) plus verified fast Grover-oracle execution for large-scale convergence sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import grover_operator
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_aer.primitives import SamplerV2
from scipy.optimize import minimize_scalar
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class AEResult:
    """Result container for Quantum Amplitude Estimation (IQAE / MLAE)."""

    amplitude: float
    ci_low: float
    ci_high: float
    oracle_queries: int
    max_grover_power: int
    grover_schedule: list[int]
    shots_per_step: list[int]
    good_counts: list[int]
    method: str
    cramer_rao_std: float | None = None


def build_grover_power_circuit(
    state_preparation: QuantumCircuit,
    objective_qubit: int,
    grover_power: int,
) -> QuantumCircuit:
    """Build Q^k A |0> with measurement on objective_qubit using Qiskit 2.6 `grover_operator`."""
    n_qubits = state_preparation.num_qubits
    qc = QuantumCircuit(n_qubits, 1)
    qc.compose(state_preparation, inplace=True)

    if grover_power > 0:
        oracle = QuantumCircuit(n_qubits, name="S_chi")
        oracle.z(objective_qubit)
        Q = grover_operator(oracle=oracle, state_preparation=state_preparation)
        Q_pow = Q.power(grover_power)
        qc.compose(Q_pow, inplace=True)

    qc.measure(objective_qubit, 0)
    return qc


def build_nisq_noise_model(
    p_1q: float = 1e-3,
    p_2q: float = 1e-2,
    p_readout: float = 1e-2,
) -> NoiseModel:
    """Construct realistic superconducting-qubit NISQ NoiseModel (IBM Heron-like native basis)."""
    noise_model = NoiseModel()
    err_1q = depolarizing_error(p_1q, 1)
    err_2q = depolarizing_error(p_2q, 2)
    ro_err = ReadoutError([[1.0 - p_readout, p_readout], [p_readout, 1.0 - p_readout]])

    noise_model.add_all_qubit_quantum_error(err_1q, ["rz", "sx", "x", "id"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cz"])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def sample_grover_power_circuit(
    state_preparation: QuantumCircuit,
    objective_qubit: int,
    grover_power: int,
    shots: int,
    noise_model: NoiseModel | None = None,
    seed: int = 42,
) -> int:
    """Execute Q^k A |0> on Qiskit Aer SamplerV2 and return number of '1' counts on objective_qubit."""
    qc = build_grover_power_circuit(state_preparation, objective_qubit, grover_power)
    basis_gates = ["cz", "id", "rz", "sx", "x"]
    if noise_model is None:
        backend = AerSimulator(method="statevector", seed_simulator=seed)
        pm = generate_preset_pass_manager(
            optimization_level=1,
            basis_gates=basis_gates,
            seed_transpiler=seed,
        )
    else:
        backend = AerSimulator(noise_model=noise_model, seed_simulator=seed)
        pm = generate_preset_pass_manager(
            optimization_level=2,
            basis_gates=basis_gates,
            seed_transpiler=seed,
        )

    t_qc = pm.run(qc)
    sampler = SamplerV2.from_backend(backend, seed=seed)
    job = sampler.run([t_qc], shots=shots)
    pub_res = job.result()[0]
    bit_counts = pub_res.data.c.get_counts()
    return int(bit_counts.get("1", 0))


def _clopper_pearson_ci(k_good: int, n_shots: int, alpha: float) -> tuple[float, float]:
    """Exact Clopper–Pearson (1 - alpha) confidence interval for Binomial(n_shots, p)."""
    lo = 0.0 if k_good == 0 else float(beta_dist.ppf(alpha / 2.0, k_good, n_shots - k_good + 1))
    hi = 1.0 if k_good == n_shots else float(beta_dist.ppf(1.0 - alpha / 2.0, k_good + 1, n_shots - k_good))
    return lo, hi


def _find_next_k(
    k_curr: int,
    theta_lo: float,
    theta_hi: float,
    up_curr: bool,
    r_factor: float = 2.0,
) -> tuple[int, bool]:
    """Grinko et al. (2021) Algorithm 1 (FindNextK) for IQAE."""
    K_curr = 4 * k_curr + 2
    theta_l = theta_lo
    theta_u = theta_hi
    width = theta_u - theta_l
    if width <= 1e-12:
        return k_curr, up_curr

    K_max = int(np.floor(np.pi / (2.0 * width)))
    # Enforce K_next = 4*k_next + 2 <= K_max
    K_max = K_max - ((K_max - 2) % 4)
    while K_max >= r_factor * K_curr:
        q = K_max / K_curr
        # Check whether [K_max * theta_l, K_max * theta_u] lies strictly in upper or lower half-circle
        ang_l = (K_max * theta_l) % (2.0 * np.pi)
        ang_u = (K_max * theta_u) % (2.0 * np.pi)
        # No wrap-around check
        if (K_max * (theta_u - theta_l)) < np.pi:
            # Upper half-circle [0, pi] => cos is decreasing => sin^2((2k+1)theta) = (1 - cos(K*theta/2))/2
            if ang_l <= ang_u and ang_u <= np.pi:
                return int((K_max - 2) // 4), True
            # Lower half-circle [pi, 2*pi]
            if ang_l >= np.pi and ang_u >= ang_l:
                return int((K_max - 2) // 4), False
        K_max -= 4

    return k_curr, up_curr


def run_iqae(
    state_preparation: QuantumCircuit,
    objective_qubit: int,
    epsilon_target: float = 0.01,
    alpha: float = 0.05,
    shots_per_round: int = 100,
    max_rounds: int = 40,
    use_circuit_sampler: bool = True,
    noise_model: NoiseModel | None = None,
    seed: int = 42,
) -> AEResult:
    """Iterative Quantum Amplitude Estimation (Grinko et al. 2021) on Qiskit 2.6 SamplerV2.

    Estimates a = sin^2(theta_a) = P(objective_qubit == 1) to precision epsilon_target
    with confidence >= (1 - alpha) using O(1 / epsilon_target) Grover oracle queries.

    Args:
        state_preparation: Unitary circuit A preparing sqrt(1-a)|psi_0>|0> + sqrt(a)|psi_1>|1>.
        objective_qubit: Index of the target objective qubit.
        epsilon_target: Target half-width precision on amplitude a.
        alpha: Significance level (e.g. 0.05 for 95% confidence interval).
        shots_per_round: Shots per IQAE iteration.
        max_rounds: Maximum adaptive rounds safeguard.
        use_circuit_sampler: If True, runs full Q^k circuits on Qiskit Aer SamplerV2 (required when
            noise_model is provided). If False (noiseless analytical-oracle fast mode), computes exact
            statevector amplitude once and draws exact Binomial(shots, sin^2((2k+1)theta_a)) samples
            for rapid large-scale convergence sweeps.
        noise_model: Optional Qiskit Aer NoiseModel for noisy NISQ evaluation.
        seed: Random seed.
    """
    if noise_model is not None:
        use_circuit_sampler = True

    rng = np.random.default_rng(seed)
    true_theta: float | None = None
    if not use_circuit_sampler:
        sv = Statevector.from_instruction(state_preparation)
        a_exact = float(np.clip(sv.probabilities([objective_qubit])[1], 0.0, 1.0))
        true_theta = float(np.arcsin(np.sqrt(a_exact)))

    # Initial interval for theta_a in [0, pi/2]
    theta_lo, theta_hi = 0.0, 0.5 * np.pi
    k = 0
    up = True

    # Union-bound alpha per round: conservative upper bound on number of rounds
    t_max = max(1, int(np.ceil(np.log2(np.pi / (8.0 * max(epsilon_target, 1e-6))))) + 6)
    alpha_round = alpha / t_max

    schedule: list[int] = []
    shots_hist: list[int] = []
    counts_hist: list[int] = []
    # Aggregate counts when staying at same k
    agg_shots: dict[int, int] = {}
    agg_good: dict[int, int] = {}
    oracle_queries = 0

    for r_idx in range(max_rounds):
        k_next, up_next = _find_next_k(k, theta_lo, theta_hi, up)
        k, up = k_next, up_next
        K = 4 * k + 2

        # Draw measurement outcomes for Q^k A |0>
        if use_circuit_sampler:
            n_good = sample_grover_power_circuit(
                state_preparation,
                objective_qubit,
                grover_power=k,
                shots=shots_per_round,
                noise_model=noise_model,
                seed=seed + 1000 * r_idx + k,
            )
        else:
            p_k = float(np.sin((2 * k + 1) * true_theta) ** 2)
            n_good = int(rng.binomial(shots_per_round, np.clip(p_k, 0.0, 1.0)))

        schedule.append(k)
        shots_hist.append(shots_per_round)
        counts_hist.append(n_good)
        oracle_queries += shots_per_round * (2 * k + 1)

        agg_shots[k] = agg_shots.get(k, 0) + shots_per_round
        agg_good[k] = agg_good.get(k, 0) + n_good

        # Confidence interval on a_k = sin^2((2k+1) * theta_a) = (1 - cos(K * theta_a / 2)) / 2
        a_k_lo, a_k_hi = _clopper_pearson_ci(agg_good[k], agg_shots[k], alpha_round)

        # Invert cos(K * theta_a) = 1 - 2 * a_k on the known half-circle [0, pi] or [pi, 2*pi]
        # Note: (2k+1)*theta_a = K * theta_a / 2, and sin^2(phi) = (1 - cos(2*phi)) / 2 = (1 - cos(K*theta))/2!
        cos_hi = float(np.clip(1.0 - 2.0 * a_k_lo, -1.0, 1.0))
        cos_lo = float(np.clip(1.0 - 2.0 * a_k_hi, -1.0, 1.0))

        # Determine integer multiple of 2*pi for K * theta_a
        n_wraps = int(np.floor((K * theta_lo) / (2.0 * np.pi)))
        if up:
            # K * theta_a in [2*pi*n_wraps, 2*pi*n_wraps + pi]: arccos is decreasing
            phi_lo = np.arccos(cos_hi)
            phi_hi = np.arccos(cos_lo)
        else:
            # K * theta_a in [2*pi*n_wraps + pi, 2*pi*(n_wraps+1)]: 2*pi - arccos is increasing
            phi_lo = 2.0 * np.pi - np.arccos(cos_lo)
            phi_hi = 2.0 * np.pi - np.arccos(cos_hi)

        new_lo = (2.0 * np.pi * n_wraps + phi_lo) / K
        new_hi = (2.0 * np.pi * n_wraps + phi_hi) / K

        # Intersect safely (handle rare statistical overshoot gracefully)
        cand_lo = max(theta_lo, new_lo)
        cand_hi = min(theta_hi, new_hi)
        if cand_lo <= cand_hi:
            theta_lo, theta_hi = cand_lo, cand_hi
        else:
            # Midpoint fallback if noisy/rare tail event caused disjoint CI
            mid_new = 0.5 * (new_lo + new_hi)
            theta_lo = max(0.0, min(theta_lo, mid_new))
            theta_hi = min(0.5 * np.pi, max(theta_hi, mid_new))

        a_lo = float(np.sin(theta_lo) ** 2)
        a_hi = float(np.sin(theta_hi) ** 2)
        if 0.5 * (a_hi - a_lo) <= epsilon_target:
            break

    a_lo = float(np.sin(theta_lo) ** 2)
    a_hi = float(np.sin(theta_hi) ** 2)
    a_est = 0.5 * (a_lo + a_hi)

    return AEResult(
        amplitude=a_est,
        ci_low=a_lo,
        ci_high=a_hi,
        oracle_queries=oracle_queries,
        max_grover_power=max(schedule) if schedule else 0,
        grover_schedule=schedule,
        shots_per_step=shots_hist,
        good_counts=counts_hist,
        method="IQAE",
    )


def run_mlae(
    state_preparation: QuantumCircuit,
    objective_qubit: int,
    evaluation_schedule: list[int] | None = None,
    shots_per_power: int = 100,
    use_circuit_sampler: bool = True,
    noise_model: NoiseModel | None = None,
    seed: int = 42,
) -> AEResult:
    """Maximum Likelihood Amplitude Estimation (Suzuki et al. 2020) on Qiskit 2.6 SamplerV2.

    Evaluates Grover powers m_k in evaluation_schedule (default exponential schedule [0, 1, 2, 4, 8])
    and maximizes the exact joint Binomial log-likelihood:
        L(theta) = sum_k [ h_k * ln(sin^2((2*m_k+1)*theta)) + (N_k - h_k) * ln(cos^2((2*m_k+1)*theta)) ]

    Also computes the exact Fisher Information I_F(a) and Cramér–Rao lower bound:
        Var(a_hat) >= 1 / I_F(a),  where I_F(theta) = 4 * sum_k N_k * (2*m_k + 1)^2,
        and by change-of-variables I_F(a) = I_F(theta) / (4 * a * (1 - a)).
    """
    if evaluation_schedule is None:
        evaluation_schedule = [0, 1, 2, 4, 8]
    if noise_model is not None:
        use_circuit_sampler = True

    rng = np.random.default_rng(seed)
    true_theta: float | None = None
    if not use_circuit_sampler:
        sv = Statevector.from_instruction(state_preparation)
        a_exact = float(np.clip(sv.probabilities([objective_qubit])[1], 0.0, 1.0))
        true_theta = float(np.arcsin(np.sqrt(a_exact)))

    counts_hist: list[int] = []
    shots_hist: list[int] = []
    oracle_queries = 0

    for idx, m_k in enumerate(evaluation_schedule):
        if use_circuit_sampler:
            h_k = sample_grover_power_circuit(
                state_preparation,
                objective_qubit,
                grover_power=m_k,
                shots=shots_per_power,
                noise_model=noise_model,
                seed=seed + 500 * idx + m_k,
            )
        else:
            p_k = float(np.sin((2 * m_k + 1) * true_theta) ** 2)
            h_k = int(rng.binomial(shots_per_power, np.clip(p_k, 0.0, 1.0)))

        counts_hist.append(h_k)
        shots_hist.append(shots_per_power)
        oracle_queries += shots_per_power * (2 * m_k + 1)

    m_arr = np.asarray(evaluation_schedule, dtype=np.float64)
    h_arr = np.asarray(counts_hist, dtype=np.float64)
    n_arr = np.asarray(shots_hist, dtype=np.float64)
    factors = 2.0 * m_arr + 1.0

    def neg_log_likelihood(theta: float) -> float:
        s2 = np.clip(np.sin(factors * theta) ** 2, 1e-15, 1.0 - 1e-15)
        return -float(np.sum(h_arr * np.log(s2) + (n_arr - h_arr) * np.log(1.0 - s2)))

    # Global coarse grid search to avoid multi-modal local optima of cos((4m+2)theta),
    # followed by high-precision bounded Brent refinement
    n_grid = max(400, 16 * (2 * max(evaluation_schedule) + 1))
    theta_grid = np.linspace(1e-7, 0.5 * np.pi - 1e-7, n_grid)
    s2_grid = np.clip(np.sin(np.outer(theta_grid, factors)) ** 2, 1e-15, 1.0 - 1e-15)
    nll_grid = -(s2_grid_log := np.log(s2_grid) @ h_arr + np.log(1.0 - s2_grid) @ (n_arr - h_arr))
    best_idx = int(np.argmin(nll_grid))
    dtheta = theta_grid[1] - theta_grid[0]
    lo_b = max(1e-8, float(theta_grid[best_idx] - 2.0 * dtheta))
    hi_b = min(0.5 * np.pi - 1e-8, float(theta_grid[best_idx] + 2.0 * dtheta))

    opt = minimize_scalar(neg_log_likelihood, bounds=(lo_b, hi_b), method="bounded")
    theta_hat = float(opt.x)
    a_hat = float(np.sin(theta_hat) ** 2)

    # Exact Fisher Information & Cramér-Rao standard deviation on amplitude a
    fisher_theta = float(4.0 * np.sum(n_arr * (factors**2)))
    # delta method: da/dtheta = sin(2*theta) = 2 * sqrt(a * (1 - a))
    da_dtheta = abs(np.sin(2.0 * theta_hat))
    cr_std = float(da_dtheta / np.sqrt(max(fisher_theta, 1e-15)))

    ci_lo = float(np.clip(a_hat - 1.96 * cr_std, 0.0, 1.0))
    ci_hi = float(np.clip(a_hat + 1.96 * cr_std, 0.0, 1.0))

    return AEResult(
        amplitude=a_hat,
        ci_low=ci_lo,
        ci_high=ci_hi,
        oracle_queries=oracle_queries,
        max_grover_power=max(evaluation_schedule),
        grover_schedule=list(evaluation_schedule),
        shots_per_step=shots_hist,
        good_counts=counts_hist,
        method="MLAE",
        cramer_rao_std=cr_std,
    )
