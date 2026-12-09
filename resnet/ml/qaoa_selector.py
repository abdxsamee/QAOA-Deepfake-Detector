"""Stage 2: QAOA-based feature selection (exact state-vector simulation in NumPy).

Feature selection is cast as a QUBO (quadratic unconstrained binary optimisation)
problem over binary variables x_i (1 = keep feature i):

    E(x) = - alpha * sum_i  rel_i * x_i                     (reward relevant features)
           + beta  * sum_{i<j} red_ij * x_i * x_j           (penalise redundant pairs)
           + lam   * (sum_i x_i - k)^2                      (keep about k features)

The QUBO energies are the diagonal cost Hamiltonian H_C of a QAOA circuit:

    |psi(gamma, beta)> = prod_{l=1..p} [ exp(-i beta_l H_M) exp(-i gamma_l H_C) ] |+>^n

with the standard X mixer H_M = sum_i X_i. The angles are tuned classically
(COBYLA) to minimise <psi|H_C|psi>; the answer is read from the most probable
low-energy bitstrings.

A 512-d ResNet embedding is far too wide for n=512 qubits, so selection is
hierarchical: (1) keep the `n_candidates` most informative features by mutual
information, (2) deal them round-robin into blocks of at most `n_qubits`, and
(3) run one QAOA per block. The union of the per-block winners is the selection.
This runs on a laptop because the simulation only ever holds 2**n_qubits amplitudes.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_selection import mutual_info_classif

MAX_QUBITS = 20


# --------------------------------------------------------------------------- QUBO
def _all_bitstrings(n: int) -> np.ndarray:
    """(2**n, n) matrix of bits. Qubit 0 is the most significant bit."""
    idx = np.arange(2**n, dtype=np.uint32)
    shifts = np.arange(n - 1, -1, -1, dtype=np.uint32)
    return ((idx[:, None] >> shifts[None, :]) & 1).astype(np.float64)


def qubo_energies(relevance, redundancy, k, alpha=1.0, beta=0.5, lam=2.0):
    """Energy of every one of the 2**n bitstrings."""
    n = len(relevance)
    bits = _all_bitstrings(n)
    linear = bits @ (-alpha * np.asarray(relevance))
    quad = 0.5 * beta * np.einsum("ij,ij->i", bits @ redundancy, bits)
    card = lam * (bits.sum(axis=1) - k) ** 2
    return linear + quad + card, bits


# --------------------------------------------------------------------------- QAOA
def _apply_mixer(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    """Apply exp(-i * beta * sum_i X_i) = tensor product of RX(2*beta) gates."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    gate = np.array([[c, s], [s, c]], dtype=np.complex128)
    t = psi.reshape((2,) * n)
    for ax in range(n):
        t = np.moveaxis(np.tensordot(gate, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def qaoa_state(params, energies, n, p):
    gammas, betas = params[:p], params[p:]
    psi = np.full(2**n, 1.0 / np.sqrt(2**n), dtype=np.complex128)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * energies)  # cost layer (diagonal)
        psi = _apply_mixer(psi, b, n)  # mixer layer
    return psi


def qaoa_expectation(params, energies, n, p):
    psi = qaoa_state(params, energies, n, p)
    return float(np.dot(np.abs(psi) ** 2, energies))


def run_qaoa(energies, n, p=2, restarts=3, maxiter=150, seed=0):
    """Optimise the QAOA angles. Returns (best_params, best_expectation)."""
    rng = np.random.default_rng(seed)
    # Energies are rescaled to [0, 1] so a good gamma range is the same for any block.
    span = energies.max() - energies.min()
    scaled = (energies - energies.min()) / (span if span > 0 else 1.0)

    ramp = np.arange(1, p + 1) / (p + 1)
    starts = [np.concatenate([ramp * np.pi, (1 - ramp) * np.pi / 2])]  # linear-ramp start
    for _ in range(restarts - 1):
        starts.append(np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)]))

    best_params, best_val = None, np.inf
    for x0 in starts:
        res = minimize(
            qaoa_expectation, x0, args=(scaled, n, p), method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.4},
        )
        if res.fun < best_val:
            best_params, best_val = res.x, res.fun
    return best_params, best_val, scaled


def _local_search(state: int, energies: np.ndarray, n: int) -> int:
    """Greedy descent over all bitstrings within Hamming distance 2 (single flips and swaps)."""
    masks = [1 << i for i in range(n)]
    masks += [masks[i] | masks[j] for i in range(n) for j in range(i + 1, n)]
    masks = np.array(masks, dtype=np.int64)
    while True:
        neighbours = state ^ masks
        best = neighbours[np.argmin(energies[neighbours])]
        if energies[best] < energies[state] - 1e-12:
            state = int(best)
        else:
            return int(state)


# --------------------------------------------------------------------------- selector
class QAOAFeatureSelector:
    def __init__(
        self,
        n_candidates=112,
        n_qubits=14,
        k_per_block=8,
        p_layers=2,
        alpha=1.0,
        beta=0.5,
        lam=2.0,
        restarts=3,
        maxiter=150,
        shots=2048,
        polish=True,
        seed=42,
    ):
        if n_qubits > MAX_QUBITS:
            raise ValueError(f"n_qubits is capped at {MAX_QUBITS} for state-vector simulation")
        self.n_candidates = n_candidates
        self.n_qubits = n_qubits
        self.k_per_block = k_per_block
        self.p_layers = p_layers
        self.alpha, self.beta, self.lam = alpha, beta, lam
        self.restarts, self.maxiter = restarts, maxiter
        self.shots = shots
        self.polish = polish
        self.seed = seed
        self.selected_: np.ndarray | None = None
        self.report_: list[dict] = []

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        n_total = X.shape[1]
        mi = mutual_info_classif(X, y, random_state=self.seed)
        rel_all = mi / (mi.max() if mi.max() > 0 else 1.0)

        m = min(self.n_candidates, n_total)
        candidates = np.argsort(-rel_all)[:m]
        n_blocks = int(np.ceil(m / self.n_qubits))
        # Round-robin dealing => every block gets a similar mix of strong and weak features.
        blocks = [candidates[i::n_blocks] for i in range(n_blocks)]

        selected, self.report_ = [], []
        for b_idx, block in enumerate(blocks):
            t0 = time.time()
            n = len(block)
            k = min(self.k_per_block, max(1, n - 1))
            rel = rel_all[block]
            corr = np.abs(np.corrcoef(X[:, block], rowvar=False))
            corr = np.nan_to_num(corr)
            np.fill_diagonal(corr, 0.0)

            energies, bits = qubo_energies(rel, corr, k, self.alpha, self.beta, self.lam)
            params, expval, scaled = run_qaoa(
                energies, n, self.p_layers, self.restarts, self.maxiter, self.seed + b_idx
            )

            probs = np.abs(qaoa_state(params, scaled, n, self.p_layers)) ** 2
            probs = probs / probs.sum()

            # Decode like a real device would: measure `shots` bitstrings, keep the best one...
            rng = np.random.default_rng(self.seed + b_idx)
            shots = rng.choice(len(probs), size=self.shots, p=probs)
            raw = int(shots[np.argmin(energies[shots])])
            # ...then polish it with a cheap classical local search (standard in hybrid QAOA pipelines).
            pick = _local_search(raw, energies, n) if self.polish else raw
            chosen_mask = bits[pick].astype(bool)
            if not chosen_mask.any():  # degenerate fallback: strongest features
                chosen_mask[np.argsort(-rel)[:k]] = True

            optimum = int(np.argmin(energies))  # known exactly because we simulate classically
            info = {
                "block": b_idx,
                "n_qubits": n,
                "k_target": k,
                "n_selected": int(chosen_mask.sum()),
                "raw_qaoa_energy": float(energies[raw]),
                "final_energy": float(energies[pick]),
                "optimal_energy": float(energies[optimum]),
                "raw_is_global_optimum": bool(raw == optimum),
                "found_global_optimum": bool(pick == optimum),
                "seconds": round(time.time() - t0, 1),
            }
            self.report_.append(info)
            selected.extend(block[chosen_mask].tolist())
            if verbose:
                print(
                    f"  QAOA block {b_idx + 1}/{n_blocks}: {n} qubits, kept {info['n_selected']}, "
                    f"raw sample optimal: {info['raw_is_global_optimum']}, "
                    f"after polish optimal: {info['found_global_optimum']}, {info['seconds']}s"
                )

        self.selected_ = np.array(sorted(selected), dtype=np.int64)
        return self

    def transform(self, X):
        return X[:, self.selected_]
