"""
Quantum Circuits for Heston Option Pricing in Qiskit 2.6+.

Implements two rigorous terminal-distribution quantum pricing circuits built on
exact Fang–Oosterlee COS-recovered Heston risk-neutral distributions:
1. Exact Multiplexed-Ry Payoff Oracle (UCRYGate): zero small-angle Taylor bias.
2. Piecewise-Linear Amplitude Function (Qiskit 2.x LinearAmplitudeFunctionGate):
   standard Stamatopoulos et al. (2020) comparator + linear ramp benchmark.

Also provides hardware-level circuit resource accounting (transpiled to IBM Heron
native gate set {cz, id, rz, sx, x} and fault-tolerant Clifford+T T-count estimates)
using Qiskit 2.x Rust-accelerated preset pass managers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import (
    LinearAmplitudeFunctionGate,
    StatePreparation,
    UCRYGate,
)
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qheston.classical.heston_cf import HestonParams, heston_cos_density


@dataclass(frozen=True)
class QuantumPricingProblem:
    """Self-contained Qiskit 2.x Amplitude Estimation problem for option pricing."""

    circuit: QuantumCircuit
    objective_qubit: int
    discount_factor: float
    post_process: callable
    exact_discrete_price: float
    grid_values: np.ndarray
    probabilities: np.ndarray
    method: str
    metadata: dict


@dataclass(frozen=True)
class CircuitResources:
    """Compiled quantum circuit resource metrics for hardware & FTQC analysis."""

    method: str
    num_qubits: int
    logical_depth: int
    transpiled_depth: int
    two_qubit_gates: int
    single_qubit_gates: int
    rz_gates: int
    estimated_t_count: int
    gate_counts: dict[str, int]


def build_heston_exact_ucry_problem(
    S0: float,
    K: float,
    T: float,
    params: HestonParams,
    num_qubits: int = 6,
    payoff: Literal["call", "put"] = "call",
    L: float = 6.0,
    N_cos: int = 256,
) -> QuantumPricingProblem:
    """Build exact COS-Heston state preparation + zero-bias UCRYGate payoff circuit.

    Quantum state construction on (num_qubits + 1) qubits:
        |0>^n |0>  --[StatePrep]-->  sum_j sqrt(p_j) |j>_n |0>
                   --[UCRYGate]--->  sum_j sqrt(p_j) |j>_n (sqrt(1 - g_j)|0> + sqrt(g_j)|1>)
    where g_j = payoff(S_0 * exp(y_j)) / M_payoff in [0, 1].
    Measuring objective qubit n in |1> has exact probability:
        a = E_discrete[payoff(S_T)] / M_payoff.

    Unlike LinearAmplitudeFunctionGate, this eliminates all c_approx Taylor approximation error
    and requires ZERO comparator ancilla qubits.
    """
    y_grid, probs, domain = heston_cos_density(T, params, num_qubits=num_qubits, L=L, N_cos=N_cos)
    S_grid = S0 * np.exp(y_grid)

    if payoff == "call":
        raw_payoffs = np.maximum(S_grid - K, 0.0)
    elif payoff == "put":
        raw_payoffs = np.maximum(K - S_grid, 0.0)
    else:
        raise ValueError(f"Unsupported payoff '{payoff}'.")

    max_payoff = float(np.max(raw_payoffs))
    disc = float(np.exp(-params.r * T))
    exact_discrete = disc * float(np.sum(probs * raw_payoffs))

    qc = QuantumCircuit(num_qubits + 1, name=f"Heston_UCRY_n{num_qubits}")
    state_qubits = list(range(num_qubits))
    obj_qubit = num_qubits

    # State preparation: exact Heston risk-neutral log-return distribution
    amplitudes = np.sqrt(np.clip(probs, 0.0, 1.0))
    amplitudes = amplitudes / np.linalg.norm(amplitudes)
    qc.append(StatePreparation(amplitudes, label="P_Heston"), state_qubits)

    if max_payoff > 1e-12:
        g_norm = np.clip(raw_payoffs / max_payoff, 0.0, 1.0)
        angles = (2.0 * np.arcsin(np.sqrt(g_norm))).tolist()
        # Qiskit UCRYGate convention: [target, ctrl_0, ctrl_1, ..., ctrl_{n-1}]
        qc.append(UCRYGate(angles), [obj_qubit] + state_qubits)

    def post_process(amplitude: float) -> float:
        return disc * max_payoff * float(amplitude)

    return QuantumPricingProblem(
        circuit=qc,
        objective_qubit=obj_qubit,
        discount_factor=disc,
        post_process=post_process,
        exact_discrete_price=exact_discrete,
        grid_values=S_grid,
        probabilities=probs,
        method="COS-Exact-UCRY",
        metadata={
            "num_state_qubits": num_qubits,
            "domain_log_return": domain,
            "max_payoff": max_payoff,
            "payoff": payoff,
        },
    )


def build_heston_laf_problem(
    S0: float,
    K: float,
    T: float,
    params: HestonParams,
    num_qubits: int = 6,
    payoff: Literal["call", "put"] = "call",
    c_approx: float = 0.25,
    L: float = 6.0,
    N_cos: int = 256,
) -> QuantumPricingProblem:
    """Build COS-Heston state preparation + Qiskit 2.x LinearAmplitudeFunctionGate (Stamatopoulos et al. 2020).

    Note: LinearAmplitudeFunctionGate requires a UNIFORM grid in price space S_T (because the
    payoff max(S_T - K, 0) is piecewise linear in S_T, not in log(S_T)). We therefore map the
    exact Heston COS density onto a uniform price grid [S_min, S_max] by integrating the exact
    log-return COS density over [ln(S_edge_j / S0), ln(S_edge_{j+1} / S0)]!
    """
    from qheston.classical.heston_cf import heston_characteristic_function, heston_cumulants

    c1, c2, c4 = heston_cumulants(T, params)
    scale = np.sqrt(c2 + np.sqrt(c4))
    y_min = c1 - L * np.sqrt(c2)
    y_max = c1 + L * np.sqrt(c2)

    S_low = float(S0 * np.exp(y_min))
    S_high = float(S0 * np.exp(y_max))
    # Ensure strike K lies strictly inside [S_low, S_high] for valid breakpoints
    margin = 0.05 * (S_high - S_low)
    if K <= S_low:
        S_low = max(1e-4, K - margin)
    if K >= S_high:
        S_high = K + margin

    M = 2**num_qubits
    S_grid = np.linspace(S_low, S_high, M)
    dS = S_grid[1] - S_grid[0]
    S_edges = np.linspace(S_low - 0.5 * dS, S_high + 0.5 * dS, M + 1)
    S_edges = np.maximum(S_edges, 1e-8)
    y_edges = np.log(S_edges / S0)

    # Integrate exact Heston COS density over log-return edges corresponding to uniform S cells
    a_cos = min(c1 - 12.0 * scale, float(y_edges[0]) - 2.0 * scale)
    b_cos = max(c1 + 12.0 * scale, float(y_edges[-1]) + 2.0 * scale)
    k = np.arange(N_cos, dtype=np.float64)
    omega = k * np.pi / (b_cos - a_cos)
    phi = heston_characteristic_function(omega, T, params)
    A_k = (2.0 / (b_cos - a_cos)) * np.real(phi * np.exp(-1j * omega * a_cos))
    A_k[0] *= 0.5

    probs = A_k[0] * (y_edges[1:] - y_edges[:-1])
    if N_cos > 1:
        ang_hi = np.outer(y_edges[1:] - a_cos, omega[1:])
        ang_lo = np.outer(y_edges[:-1] - a_cos, omega[1:])
        probs = probs + ((np.sin(ang_hi) - np.sin(ang_lo)) / omega[1:][None, :]) @ A_k[1:]
    probs = np.maximum(probs, 0.0)
    probs = probs / float(np.sum(probs))

    if payoff == "call":
        slopes = [0.0, 1.0]
        offsets = [0.0, 0.0]
        f_min, f_max = 0.0, float(S_high - K)
        raw_payoffs = np.maximum(S_grid - K, 0.0)
    elif payoff == "put":
        slopes = [-1.0, 0.0]
        offsets = [float(K - S_low), 0.0]
        f_min, f_max = 0.0, float(K - S_low)
        raw_payoffs = np.maximum(K - S_grid, 0.0)
    else:
        raise ValueError(f"Unsupported payoff '{payoff}'.")

    laf_gate = LinearAmplitudeFunctionGate(
        num_state_qubits=num_qubits,
        slope=slopes,
        offset=offsets,
        domain=(S_low, S_high),
        image=(f_min, f_max),
        rescaling_factor=c_approx,
        breakpoints=[S_low, float(K)],
    )

    total_qubits = laf_gate.num_qubits
    qc = QuantumCircuit(total_qubits, name=f"Heston_LAF_n{num_qubits}")
    amplitudes = np.sqrt(np.clip(probs, 0.0, 1.0))
    amplitudes = amplitudes / np.linalg.norm(amplitudes)
    qc.append(StatePreparation(amplitudes, label="P_Heston"), list(range(num_qubits)))
    qc.append(laf_gate, list(range(total_qubits)))

    disc = float(np.exp(-params.r * T))
    exact_discrete = disc * float(np.sum(probs * raw_payoffs))

    def post_process(amplitude: float) -> float:
        return disc * float(laf_gate.post_processing(float(amplitude)))

    return QuantumPricingProblem(
        circuit=qc,
        objective_qubit=num_qubits,
        discount_factor=disc,
        post_process=post_process,
        exact_discrete_price=exact_discrete,
        grid_values=S_grid,
        probabilities=probs,
        method=f"COS-LAF(c={c_approx})",
        metadata={
            "num_state_qubits": num_qubits,
            "total_qubits": total_qubits,
            "domain_price": (S_low, S_high),
            "c_approx": c_approx,
            "payoff": payoff,
        },
    )


def exact_statevector_price(problem: QuantumPricingProblem) -> tuple[float, float]:
    """Compute exact noiseless quantum amplitude and option price via Qiskit Statevector."""
    sv = Statevector.from_instruction(problem.circuit)
    amp = float(sv.probabilities([problem.objective_qubit])[1])
    return problem.post_process(amp), amp


def analyze_circuit_resources(
    circuit: QuantumCircuit,
    method: str,
    optimization_level: int = 3,
    synthesis_eps: float = 1e-4,
) -> CircuitResources:
    """Transpile circuit to IBM Heron native basis {cz, id, rz, sx, x} and estimate FTQC T-count.

    Uses Qiskit 2.x Rust preset pass manager (`generate_preset_pass_manager`).
    Fault-tolerant T-count uses Ross–Selinger (2016) optimal Clifford+T synthesis bound:
        T_count(Rz(theta)) ~ 3 * log2(1 / synthesis_eps)  for non-Clifford Rz angles.
    """
    basis_gates = ["cz", "id", "rz", "sx", "x"]
    pm = generate_preset_pass_manager(
        optimization_level=optimization_level,
        basis_gates=basis_gates,
        seed_transpiler=42,
    )
    t_qc = pm.run(circuit)
    counts = dict(t_qc.count_ops())
    two_q = int(counts.get("cz", 0))
    rz_total = int(counts.get("rz", 0))

    # Count non-Clifford Rz rotations (angles not multiples of pi/2)
    non_clifford_rz = 0
    for inst in t_qc.data:
        if inst.operation.name == "rz":
            angle = float(inst.operation.params[0])
            # Check if angle is an integer multiple of pi/2 (Clifford)
            rem = abs((angle / (np.pi / 2.0)) - round(angle / (np.pi / 2.0)))
            if rem > 1e-6:
                non_clifford_rz += 1

    # Ross-Selinger (2016) optimal synthesis: ~3 * log2(1/eps) T gates per arbitrary Rz
    t_per_rz = int(np.ceil(3.0 * np.log2(1.0 / synthesis_eps)))
    est_t_count = non_clifford_rz * t_per_rz
    single_q = int(sum(v for k, v in counts.items() if k not in ("cz", "barrier", "measure")))

    return CircuitResources(
        method=method,
        num_qubits=t_qc.num_qubits,
        logical_depth=circuit.depth(),
        transpiled_depth=t_qc.depth(),
        two_qubit_gates=two_q,
        single_qubit_gates=single_q,
        rz_gates=rz_total,
        estimated_t_count=est_t_count,
        gate_counts=counts,
    )
