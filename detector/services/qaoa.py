"""Reproducible QAOA feature-selection experiments for 12 binary variables."""
import os
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize
from detector.services.features import FEATURE_NAMES

DEFAULT_K = 4

def _qubo_cost(bits, linear, quadratic):
    value = sum(linear[i] * bits[i] for i in range(len(bits)))
    for (i, j), coeff in quadratic.items():
        value += coeff * bits[i] * bits[j]
    return float(value)

def build_feature_selection_qubo(X, y, cardinality=DEFAULT_K, cardinality_penalty=2.0, redundancy_penalty=0.15):
    n = X.shape[1]
    means0, means1 = X[y == 0].mean(axis=0), X[y == 1].mean(axis=0)
    pooled = X.std(axis=0) + 1e-8
    relevance = np.abs(means1 - means0) / pooled
    relevance = relevance / (relevance.max() + 1e-8)
    corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)), nan=0.0)
    k = min(int(cardinality), n)
    lam = float(cardinality_penalty)
    linear = {i: -float(relevance[i]) + lam * (1 - 2*k) for i in range(n)}
    quadratic = {(i, j): 2*lam + redundancy_penalty*float(corr[i, j])
                 for i in range(n) for j in range(i+1, n)}
    return linear, quadratic, relevance.tolist()

def _make_circuit(params, n, linear, quadratic, reps, measure=False):
    betas, gammas = params[:reps], params[reps:]
    qc = QuantumCircuit(n, n if measure else 0)
    qc.h(range(n))
    z_linear = []
    for i in range(n):
        zc = -linear[i] / 2.0
        for (a, b), c in quadratic.items():
            if i == a or i == b:
                zc -= c / 4.0
        z_linear.append(zc)
    for beta, gamma in zip(betas, gammas):
        for i, zc in enumerate(z_linear):
            qc.rz(2 * gamma * zc, i)
        for (i, j), c in quadratic.items():
            qc.rzz(gamma * c / 2.0, i, j)
        for i in range(n):
            qc.rx(2 * beta, i)
    if measure:
        qc.measure(range(n), range(n))
    return qc

def _enumerate_exact(n, linear, quadratic):
    energies = np.empty(2**n, dtype=float)
    for idx in range(2**n):
        bits = [(idx >> i) & 1 for i in range(n)]
        energies[idx] = _qubo_cost(bits, linear, quadratic)
    best = int(np.argmin(energies))
    return float(energies[best]), [i for i in range(n) if (best >> i) & 1], energies

def _one_qaoa_run(linear, quadratic, reps, shots, seed, cardinality, maxiter=60):
    n = len(linear)
    def objective(params):
        state = Statevector.from_instruction(_make_circuit(params, n, linear, quadratic, reps))
        probs = state.probabilities()
        # Basis index bit i corresponds to qubit i.
        return float(sum(p * _qubo_cost([(idx >> i) & 1 for i in range(n)], linear, quadratic)
                         for idx, p in enumerate(probs)))
    rng = np.random.default_rng(seed)
    initial = rng.uniform(0.05, 0.9, 2*reps)
    opt = minimize(objective, initial, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.35})
    probs = Statevector.from_instruction(_make_circuit(opt.x, n, linear, quadratic, reps)).probabilities()
    counts = rng.multinomial(shots, probs / probs.sum())
    observed = np.flatnonzero(counts)
    feasible = [int(i) for i in observed if int(i).bit_count() == cardinality]
    pool = feasible or [int(i) for i in observed]
    idx = min(pool, key=lambda i: _qubo_cost([(i >> j) & 1 for j in range(n)], linear, quadratic))
    bits = [(idx >> i) & 1 for i in range(n)]
    return {"seed": int(seed), "reps": reps, "energy": float(opt.fun),
            "best_sample_energy": _qubo_cost(bits, linear, quadratic),
            "selected_features": [i for i, bit in enumerate(bits) if bit],
            "selected_names": [FEATURE_NAMES[i] for i, bit in enumerate(bits) if bit],
            "optimizer_evaluations": int(opt.nfev), "shots": int(shots),
            "optimal_parameters": [float(v) for v in opt.x]}

def _greedy_selection(n, linear, quadratic, k):
    chosen = []
    remaining = set(range(n))
    while len(chosen) < min(k, n):
        candidates = []
        for candidate in remaining:
            trial = chosen + [candidate]
            bits = [int(i in trial) for i in range(n)]
            candidates.append((_qubo_cost(bits, linear, quadratic), candidate))
        _, best = min(candidates)
        chosen.append(best); remaining.remove(best)
    return sorted(chosen)

def run_qaoa_experiments(X, y, reps_values=(1, 2, 3), seeds=range(10), shots=2048, cardinality=DEFAULT_K, maxiter=80):
    linear, quadratic, relevance = build_feature_selection_qubo(X, y, cardinality=cardinality)
    n = X.shape[1]
    exact_energy, exact_selected, all_energies = _enumerate_exact(n, linear, quadratic)
    runs_by_depth = {}
    for reps in reps_values:
        runs = [_one_qaoa_run(linear, quadratic, reps, shots, int(seed), min(cardinality, n), maxiter=maxiter) for seed in seeds]
        runs_by_depth[str(reps)] = runs
    depth_summaries = {}
    for depth, runs in runs_by_depth.items():
        best = min(runs, key=lambda r: r["best_sample_energy"])
        frequencies = {name: sum(name in r["selected_names"] for r in runs) for name in FEATURE_NAMES}
        depth_summaries[depth] = {
            "best_run": best,
            "mean_energy": float(np.mean([r["energy"] for r in runs])),
            "std_energy": float(np.std([r["energy"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
            "mean_best_sample_energy": float(np.mean([r["best_sample_energy"] for r in runs])),
            "optimal_sample_runs": sum(abs(r["best_sample_energy"] - exact_energy) < 1e-8 for r in runs),
            "feature_selection_frequency": frequencies,
            "runs": runs,
        }
    greedy = _greedy_selection(n, linear, quadratic, cardinality)
    exact_names = [FEATURE_NAMES[i] for i in exact_selected]
    return {
        "backend": "local_statevector", "hardware_note": "Stage 2 simulator; no IBM hardware job submitted",
        "feature_count": n, "cardinality": min(cardinality, n), "shots": shots,
        "relevance": relevance, "exact_classical_optimum_energy": exact_energy,
        "exact_classical_selected": exact_selected, "exact_classical_selected_names": exact_names,
        "greedy_selected": greedy, "greedy_selected_names": [FEATURE_NAMES[i] for i in greedy],
        "depth_summaries": depth_summaries, "runs_by_depth": runs_by_depth,
        "qubo_variable_count": n, "qubo_state_count": 2**n,
        "qaoa_depths": list(reps_values), "random_seeds": [int(s) for s in seeds],
        "classical_energy_gap_note": "QAOA energy is compared with exact QUBO minimum; QUBO energy is not a classifier metric.",
    }

def run_ibm_hardware(qc, shots=2048):
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    backend_name = os.environ.get("IBM_QUANTUM_BACKEND")
    if not token:
        raise RuntimeError("Set IBM_QUANTUM_TOKEN before requesting IBM hardware.")
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    service = QiskitRuntimeService(channel="ibm_quantum", token=token, instance=instance or None)
    backend = service.backend(backend_name) if backend_name else service.least_busy(operational=True, simulator=False, min_num_qubits=qc.num_qubits)
    measured = qc.copy(); measured.measure_all()
    compiled = transpile(measured, backend=backend, optimization_level=1)
    job = SamplerV2(mode=backend).run([compiled], shots=shots)
    result = job.result()[0]
    return {"backend": backend.name, "job_id": job.job_id(), "counts": {str(k): int(v) for k, v in result.data.meas.get_counts().items()}, "shots": shots}
