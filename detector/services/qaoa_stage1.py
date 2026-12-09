import os
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

def _qubo_cost(bits, linear, quadratic):
    value = sum(linear[i] * bits[i] for i in range(len(bits)))
    for (i,j), coeff in quadratic.items():
        value += coeff * bits[i] * bits[j]
    return float(value)

def build_feature_selection_qubo(X, y, cardinality_penalty=0.35, redundancy_penalty=0.15):
    """
    Six-bit QUBO: select informative features while penalizing redundant pairs
    and deviation from selecting k=3 features. Relevance is absolute standardized
    class-mean separation. This is a transparent research baseline, not a claim
    that QAOA learns image authenticity.
    """
    n = X.shape[1]
    means0 = X[y == 0].mean(axis=0)
    means1 = X[y == 1].mean(axis=0)
    pooled = X.std(axis=0) + 1e-8
    relevance = np.abs(means1 - means0) / pooled
    relevance = relevance / (relevance.max() + 1e-8)
    corr = np.corrcoef(X, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0)
    k = min(3, n)
    # Minimize -relevance*x + lambda*(sum(x)-k)^2 + redundancy*x_i*x_j
    lam = cardinality_penalty
    linear = {}
    quadratic = {}
    for i in range(n):
        linear[i] = -float(relevance[i]) + lam*(1 - 2*k)
    for i in range(n):
        for j in range(i+1, n):
            quadratic[(i,j)] = 2*lam + redundancy_penalty*float(corr[i,j])
    return linear, quadratic, relevance.tolist()

def _make_circuit(params, n, linear, quadratic, reps):
    betas = params[:reps]
    gammas = params[reps:]
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for beta, gamma in zip(betas, gammas):
        # QUBO diagonal terms: x=(1-Z)/2. Implement phase separator by
        # evaluating diagonal energies through equivalent RZ/RZZ terms.
        # Constants/global phase are omitted.
        z_linear = []
        for i in range(n):
            zc = -linear[i] / 2.0
            for (a,b), c in quadratic.items():
                if i == a or i == b:
                    zc -= c / 4.0
            z_linear.append(zc)
        for i, zc in enumerate(z_linear):
            qc.rz(2 * gamma * zc, i)
        for (i,j), c in quadratic.items():
            qc.rzz(gamma * c / 2.0, i, j)
        for i in range(n):
            qc.rx(2*beta, i)
    return qc

def run_qaoa(X, y, backend_mode="simulator", reps=1, shots=2048):
    linear, quadratic, relevance = build_feature_selection_qubo(X, y)
    n = X.shape[1]
    def objective(params):
        qc = _make_circuit(params, n, linear, quadratic, reps)
        state = Statevector.from_instruction(qc)
        probs = state.probabilities()
        return sum(float(p) * _qubo_cost(
            [(idx >> i) & 1 for i in range(n)], linear, quadratic
        ) for idx,p in enumerate(probs))
    rng = np.random.default_rng(42)
    initial = rng.uniform(0.05, 0.9, 2*reps)
    opt = minimize(objective, initial, method="COBYLA",
                   options={"maxiter": 120, "rhobeg": 0.4})
    qc = _make_circuit(opt.x, n, linear, quadratic, reps)
    exact_probs = Statevector.from_instruction(qc).probabilities()
    counts = rng.multinomial(shots, exact_probs / exact_probs.sum())
    best_idx = int(np.argmax(counts))
    selected = [i for i in range(n) if (best_idx >> i) & 1]
    # Classical exact optimum is feasible for this deliberately small 6-bit QUBO.
    all_bits = np.arange(2**n)
    energies = []
    for idx in all_bits:
        bits = [(int(idx) >> i) & 1 for i in range(n)]
        energies.append(_qubo_cost(bits, linear, quadratic))
    classical_idx = int(np.argmin(energies))
    classical_selected = [i for i in range(n) if (classical_idx >> i) & 1]
    result = {
        "selected_features": selected,
        "selected_names": [__import__("detector.services.features", fromlist=["FEATURE_NAMES"]).FEATURE_NAMES[i] for i in selected],
        "qaoa_energy": float(opt.fun),
        "qaoa_best_sample_energy": float(energies[best_idx]),
        "classical_optimum_energy": float(energies[classical_idx]),
        "classical_selected_names": [__import__("detector.services.features", fromlist=["FEATURE_NAMES"]).FEATURE_NAMES[i] for i in classical_selected],
        "optimizer_evaluations": int(opt.nfev),
        "shots": shots,
        "backend": "local_statevector",
        "hardware_note": "Simulator result",
        "relevance": relevance,
    }
    if backend_mode == "ibm":
        result.update(run_ibm_hardware(qc, shots))
    return result

def run_ibm_hardware(qc, shots):
    """
    Optional IBM Quantum execution via Qiskit Runtime SamplerV2.
    Configure IBM_QUANTUM_TOKEN and IBM_QUANTUM_INSTANCE in environment.
    Circuit measures all feature-selection qubits. Requires IBM Runtime access.
    """
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    backend_name = os.environ.get("IBM_QUANTUM_BACKEND")
    if not token:
        raise RuntimeError("Set IBM_QUANTUM_TOKEN before requesting IBM hardware.")
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    service = QiskitRuntimeService(channel="ibm_quantum", token=token, instance=instance or None)
    backend = service.backend(backend_name) if backend_name else service.least_busy(
        operational=True, simulator=False, min_num_qubits=qc.num_qubits
    )
    measured = qc.copy()
    measured.measure_all()
    compiled = transpile(measured, backend=backend, optimization_level=1)
    sampler = SamplerV2(mode=backend)
    job = sampler.run([compiled], shots=shots)
    pub_result = job.result()[0]
    counts = pub_result.data.meas.get_counts()
    result = {
        "backend": backend.name,
        "hardware_note": f"IBM Quantum job {job.job_id()}",
        "ibm_job_id": job.job_id(),
        "ibm_counts": {str(k): int(v) for k,v in counts.items()},
    }
    return result
