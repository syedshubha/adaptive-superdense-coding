"""Recreate the states in Table I and quantify the paper's diagnostic examples."""

import numpy as np

from . import qmetrics as qm


def _projector(ket):
    return np.outer(ket, ket.conj())


def _table_states():
    zero, one = np.eye(2)
    plus = (zero + one) / np.sqrt(2)
    psi_plus = np.kron(qm.X, qm.I2) @ qm.phi_plus
    rho_11 = _projector(np.kron(one, one))

    return (
        ("Maximally mixed", np.eye(4) / 4),
        ("Bell mixture (1/4 Phi+, 3/4 Psi+)", qm.rho_phi_plus / 4 + 3 * _projector(psi_plus) / 4),
        ("Equal mixture of |+0> and |11>", (_projector(np.kron(plus, zero)) + rho_11) / 2),
        ("Equal mixture of |0+> and |11>", (_projector(np.kron(zero, plus)) + rho_11) / 2),
        ("Fully dephased (q=1)", qm.apply(qm.rho_phi_plus, kraus_B=qm.K_phase_damping(1))),
        ("Werner (p=2/3)", qm.apply(qm.rho_phi_plus, kraus_A=qm.K_depolarizing(2 / 3))),
        (
            "Amplitude damping (p=2*sqrt(2)-2)",
            qm.apply(qm.rho_phi_plus, kraus_A=qm.K_amplitude_damping(2 * np.sqrt(2) - 2)),
        ),
        ("Thermal damping (p=0.8, N=0)", qm.fam_GAD(0.8, 0)),
        ("Thermal damping (p=0.8, N=0.5)", qm.fam_GAD(0.8, 0.5)),
    )


def make_table_one():
    """Compute the four metric columns at full numerical precision."""
    return [
        {
            "case": case,
            "fidelity": qm.fidelity(rho),
            "eof": qm.eof(rho),
            "discord_b_given_a": qm.discord(rho, meas_on=0),
            "discord_a_given_b": qm.discord(rho, meas_on=1),
        }
        for case, rho in _table_states()
    ]


def _thermal_diagnostics(sweeps, targets):
    p = sweeps["GAD_p"]
    bath_populations = sweeps["GAD_q"]
    p_index = int(np.argmin(np.abs(p - 0.8)))
    if not np.isclose(p[p_index], 0.8):
        raise ValueError("The thermal sweep must contain p=0.8")

    chi = targets["GAD_chi"].reshape(len(bath_populations), len(p))
    success = targets["GAD_ps"].reshape(chi.shape)
    examples = []
    for index in (0, len(bath_populations) - 1):
        population = float(bath_populations[index])
        rho = qm.fam_GAD(0.8, population)
        examples.append({
            "bath_excitation": population,
            "fidelity": float(sweeps["GAD_F"][index, p_index]),
            "eof": float(sweeps["GAD_EoF"][index, p_index]),
            "discord_b_given_a": float(sweeps["GAD_QD"][index, p_index]),
            "discord_a_given_b": float(sweeps["GAD_QDB"][index, p_index]),
            "holevo_bits": float(chi[index, p_index]),
            "symbol_error_rate": float(1 - success[index, p_index]),
            "z_a": float(np.trace(qm.ptrace(rho, keep=0) @ qm.Z).real),
        })

    return {
        "damping_probability": 0.8,
        "examples": examples,
        "max_fidelity_range_over_bath_population": float(np.ptp(sweeps["GAD_F"], axis=0).max()),
        "max_fidelity_error_vs_closed_form": float(
            np.max(np.abs(sweeps["GAD_F"] - (1 + np.sqrt(1 - p)) ** 2 / 4))
        ),
        "max_abs_discord_gap_at_n_half": float(
            np.max(np.abs(sweeps["GAD_QD"][-1] - sweeps["GAD_QDB"][-1]))
        ),
    }


def _bell_diagonal_error(sweeps):
    correlations = [np.kron(pauli, pauli) for pauli in (qm.X, qm.Y, qm.Z)]
    error = 0.0
    for family in ("DEP_PD", "BF_PF"):
        state = qm.FAMILIES[family]["fn"]
        for i, q in enumerate(sweeps[family + "_q"]):
            for j, p in enumerate(sweeps[family + "_p"]):
                rho = state(p, q)
                coefficients = [np.trace(rho @ operator).real for operator in correlations]
                expected = qm.discord_bell_diagonal(*coefficients)
                for direction in ("QD", "QDB"):
                    error = max(error, abs(expected - sweeps[f"{family}_{direction}"][i, j]))
    return float(error)


def paper_diagnostics(sweeps, targets):
    """Return full-precision checks using the same states as both paper tables."""
    family_checks = {}
    for family in qm.FAMILIES:
        gap = sweeps[family + "_QD"] - sweeps[family + "_QDB"]
        fidelity = sweeps[family + "_F"].ravel()
        family_checks[family] = {
            "max_abs_discord_gap": float(np.max(np.abs(gap))),
            "max_discord_b_given_a_minus_a_given_b": float(np.max(gap)),
            "max_abs_decoder_success_minus_fidelity": float(
                np.max(np.abs(targets[family + "_ps"] - fidelity))
            ),
        }

    return {
        "thermal_damping": _thermal_diagnostics(sweeps, targets),
        "families": family_checks,
        "max_abs_discord_error_vs_bell_diagonal_formula": _bell_diagonal_error(sweeps),
        "table_one_mirrored_state_mutual_information_bits": [
            qm.mutual_information(rho) for _, rho in _table_states()[2:4]
        ],
    }
