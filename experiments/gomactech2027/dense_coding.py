"""Uniform Pauli ensemble, fixed Bell decoder, and Table II fits."""

import numpy as np

from . import qmetrics as qm


PAULIS = (qm.I2, qm.X, qm.Z, qm.Z @ qm.X)
MESSAGE_STATES = tuple(
    qm.apply(qm.rho_phi_plus, kraus_A=[pauli]) for pauli in PAULIS
)


def dense_coding_targets(sweeps):
    targets = {}
    for name, family in qm.FAMILIES.items():
        primary, secondary = sweeps[f"{name}_p"], sweeps[f"{name}_q"]
        holevo = np.empty((secondary.size, primary.size))
        success = np.empty_like(holevo)
        for row, q in enumerate(secondary):
            for column, p in enumerate(primary):
                received = [family["fn"](p, q, message) for message in MESSAGE_STATES]
                holevo[row, column] = qm.vn(np.mean(received, axis=0)) - np.mean([
                    qm.vn(state) for state in received
                ])
                success[row, column] = np.mean([
                    qm.fidelity(state, target)
                    for state, target in zip(received, MESSAGE_STATES, strict=True)
                ])
        targets.update({
            f"{name}_F": sweeps[f"{name}_F"].ravel(),
            f"{name}_E": sweeps[f"{name}_EoF"].ravel(),
            f"{name}_D": sweeps[f"{name}_QD"].ravel(),
            f"{name}_chi": holevo.ravel(),
            f"{name}_ps": success.ravel(),
        })
    return targets


def _design_matrices(fidelity, eof, discord):
    f, e, d = fidelity, eof, discord
    ones = np.ones_like(f)
    return {
        "F": np.column_stack((ones, f, f**2)),
        "EoF, QD": np.column_stack((ones, e, d, e**2, d**2, e * d)),
        "F, EoF, QD": np.column_stack((ones, f, e, d, f**2, e**2, d**2, f * e, f * d, e * d)),
    }


def _r_squared(train_x, train_y, test_x, test_y):
    coefficients, *_ = np.linalg.lstsq(train_x, train_y, rcond=None)
    residual = test_y - test_x @ coefficients
    return float(1 - np.sum(residual**2) / np.sum((test_y - test_y.mean())**2))


def make_table_two(targets):
    designs = {
        name: _design_matrices(targets[f"{name}_F"], targets[f"{name}_E"], targets[f"{name}_D"])
        for name in qm.FAMILIES
    }
    holevo = {name: targets[f"{name}_chi"] for name in qm.FAMILIES}
    rows = []
    for predictors in next(iter(designs.values())):
        row = {"predictors": predictors}
        for name in qm.FAMILIES:
            test_x, test_y = designs[name][predictors], holevo[name]
            row[f"in_sample_{name}"] = _r_squared(test_x, test_y, test_x, test_y)
        for name in qm.FAMILIES:
            training_families = [other for other in qm.FAMILIES if other != name]
            train_x = np.concatenate([designs[other][predictors] for other in training_families])
            train_y = np.concatenate([holevo[other] for other in training_families])
            row[f"held_out_{name}"] = _r_squared(
                train_x, train_y, designs[name][predictors], holevo[name]
            )
        rows.append(row)
    return rows
