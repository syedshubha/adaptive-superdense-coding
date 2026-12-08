"""
Two-qubit correlation metrics and noise channels for the GOMACTech 2027 abstract.

Conventions
-----------
* Qubit A (index 0) is the qubit Alice transmits; qubit B (index 1) is the
  qubit Bob keeps in memory.
* Fidelity is the squared overlap F = <Phi+| rho |Phi+>.
* Quantum discord is delta(B|A) = I(A:B) - J(B|A), with the classical
  correlation J(B|A) = S(rho_B) - min_{Pi_A} sum_k p_k S(rho_{B|k}) obtained by
  optimising over projective measurements on A.  NOTE: the entropy of the
  UNMEASURED subsystem, S(rho_B), enters here.  (Algorithm 1 of
  arXiv:2504.12565 and the accompanying notebook used S(rho_A) at this step;
  that is corrected here.)
* Discord in the other direction, delta(A|B), is obtained by measuring B.
"""
import numpy as np
from scipy.optimize import minimize

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

phi_plus = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
rho_phi_plus = np.outer(phi_plus, phi_plus.conj())


# ---------------------------------------------------------------- entropies
def vn(rho):
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    w = w[w > 1e-12]
    return float(-np.sum(w * np.log2(w)))


def ptrace(rho, keep):
    """Reduced state of qubit `keep` (0 = A, 1 = B) of a two-qubit rho."""
    r = rho.reshape(2, 2, 2, 2)
    return np.einsum('ijik->jk', r) if keep == 1 else np.einsum('ijkj->ik', r)


def fidelity(rho, target=rho_phi_plus):
    """Squared-overlap fidelity to a pure target state."""
    return float(np.real(np.trace(rho @ target)))


# ---------------------------------------------------------------- entanglement
def concurrence(rho):
    YY = np.kron(Y, Y)
    R = rho @ YY @ rho.conj() @ YY
    w = np.sqrt(np.abs(np.sort(np.real(np.linalg.eigvals(R)))[::-1]))
    return max(0.0, w[0] - w[1] - w[2] - w[3])


def binary_entropy(x):
    if x <= 0 or x >= 1:
        return 0.0
    return float(-x * np.log2(x) - (1 - x) * np.log2(1 - x))


def eof(rho):
    C = concurrence(rho)
    if C < 1e-12:
        return 0.0
    return binary_entropy((1 + np.sqrt(1 - C ** 2)) / 2)


# ---------------------------------------------------------------- discord
def _projectors(theta, phi):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    v0 = np.array([c, s * np.exp(1j * phi)])
    v1 = np.array([s, -c * np.exp(1j * phi)])
    return np.outer(v0, v0.conj()), np.outer(v1, v1.conj())


def classical_correlation(rho, meas_on=0, n_grid=13):
    """J = S(rho_unmeasured) - min over projective measurements on `meas_on`
    of the average conditional entropy of the unmeasured qubit."""
    other = 1 - meas_on
    S_unmeasured = vn(ptrace(rho, other))

    def cond_ent(x):
        H = 0.0
        for P in _projectors(*x):
            M = np.kron(P, I2) if meas_on == 0 else np.kron(I2, P)
            MrM = M @ rho @ M
            pk = np.real(np.trace(MrM))
            if pk > 1e-10:
                H += pk * vn(ptrace(MrM / pk, other))
        return H

    # coarse grid over the half sphere (a measurement is a +/- n pair), then
    # local refinement from the best grid point(s)
    grid = [(th, ph) for th in np.linspace(0, np.pi, n_grid)
            for ph in np.linspace(0, np.pi, n_grid, endpoint=False)]
    vals = np.array([cond_ent(g) for g in grid])
    best = vals.min()
    for idx in np.argsort(vals)[:3]:
        r = minimize(cond_ent, grid[idx], method='Nelder-Mead',
                     options={'xatol': 1e-5, 'fatol': 1e-9, 'maxiter': 300})
        best = min(best, r.fun)
    return S_unmeasured - best


def mutual_information(rho):
    return vn(ptrace(rho, 0)) + vn(ptrace(rho, 1)) - vn(rho)


def discord(rho, meas_on=0):
    """delta with the measurement on qubit `meas_on` (0 = A, default)."""
    d = mutual_information(rho) - classical_correlation(rho, meas_on)
    return max(0.0, float(d))


def discord_bell_diagonal(c1, c2, c3):
    """Closed form (Luo, PRA 77, 042303 (2008)) used only as a cross-check."""
    lam = np.array([1 - c1 - c2 - c3, 1 - c1 + c2 + c3,
                    1 + c1 - c2 + c3, 1 + c1 + c2 - c3]) / 4
    lam = lam[lam > 1e-12]
    S_AB = float(-np.sum(lam * np.log2(lam)))
    c = max(abs(c1), abs(c2), abs(c3))
    # I(A:B) = 2 - S(AB); J = 1 - h((1+c)/2)
    I = 2 - S_AB
    J = 1 - binary_entropy((1 + c) / 2)
    return I - J


# ---------------------------------------------------------------- channels
def apply(rho, kraus_A=None, kraus_B=None):
    if kraus_A is not None:
        rho = sum(np.kron(k, I2) @ rho @ np.kron(k, I2).conj().T for k in kraus_A)
    if kraus_B is not None:
        rho = sum(np.kron(I2, k) @ rho @ np.kron(I2, k).conj().T for k in kraus_B)
    return rho


def K_amplitude_damping(p):
    return [np.array([[1, 0], [0, np.sqrt(1 - p)]], dtype=complex),
            np.array([[0, np.sqrt(p)], [0, 0]], dtype=complex)]


def K_generalized_amplitude_damping(p, N):
    """Thermal (finite-temperature) amplitude damping: p = damping
    probability, N in [0, 1/2] = excited-state population of the bath.
    N = 0 recovers ordinary amplitude damping."""
    a = np.sqrt(1 - N)
    b = np.sqrt(N)
    return [a * np.array([[1, 0], [0, np.sqrt(1 - p)]], dtype=complex),
            a * np.array([[0, np.sqrt(p)], [0, 0]], dtype=complex),
            b * np.array([[np.sqrt(1 - p), 0], [0, 1]], dtype=complex),
            b * np.array([[0, 0], [np.sqrt(p), 0]], dtype=complex)]


def K_phase_damping(q):
    """With probability q the qubit is fully dephased in the Z basis."""
    return [np.sqrt(q) * np.diag([1, 0]).astype(complex),
            np.sqrt(q) * np.diag([0, 1]).astype(complex),
            np.sqrt(1 - q) * I2.astype(complex)]


def K_depolarizing(p):
    """rho -> (1-p) rho + p I/2."""
    return [np.sqrt(1 - 3 * p / 4) * I2.astype(complex),
            np.sqrt(p / 4) * X, np.sqrt(p / 4) * Y, np.sqrt(p / 4) * Z]


def K_bit_flip(p):
    return [np.sqrt(1 - p) * I2.astype(complex), np.sqrt(p) * X]


def K_phase_flip(p):
    return [np.sqrt(1 - p) * I2.astype(complex), np.sqrt(p) * Z]


# Noise families used in the abstract -----------------------------------------
# Each maps (primary parameter p, secondary parameter q) -> two-qubit state.
def fam_DEP_PD(p, q, rho=rho_phi_plus):     # depolarizing on A, dephasing on B
    return apply(rho, K_depolarizing(p), K_phase_damping(q))


def fam_BF_PF(p, q, rho=rho_phi_plus):      # bit flip on A, phase flip on B  (Pauli link)
    return apply(rho, K_bit_flip(p), K_phase_flip(q))


def fam_GAD(p, N, rho=rho_phi_plus):        # thermal amplitude damping on A (bath excitation N)
    return apply(rho, K_generalized_amplitude_damping(p, N), None)


def fam_AD_DEP(p, q, rho=rho_phi_plus):     # loss on A, depolarizing memory on B
    return apply(rho, K_amplitude_damping(p), K_depolarizing(q))


FAMILIES = {
    'DEP_PD': dict(fn=fam_DEP_PD, p=np.linspace(0.0, 1.0, 41), q=np.linspace(0.1, 1.0, 10)),
    'BF_PF': dict(fn=fam_BF_PF, p=np.linspace(0.0, 0.5, 41), q=np.linspace(0.05, 0.5, 10)),
    'GAD': dict(fn=fam_GAD, p=np.linspace(0.0, 1.0, 41), q=np.linspace(0.0, 0.5, 11)),
    'AD_DEP': dict(fn=fam_AD_DEP, p=np.linspace(0.0, 1.0, 41), q=np.linspace(0.1, 1.0, 10)),
}
