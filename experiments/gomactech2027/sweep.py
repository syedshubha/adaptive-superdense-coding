"""Recompute both directional discords and other metrics on the paper grids."""

import numpy as np

from . import qmetrics as qm


def sweep_families():
    sweeps = {}
    for name, family in qm.FAMILIES.items():
        primary, secondary = family["p"], family["q"]
        metrics = {
            key: np.empty((secondary.size, primary.size))
            for key in ("F", "EoF", "QD", "QDB")
        }
        for row, q in enumerate(secondary):
            for column, p in enumerate(primary):
                rho = family["fn"](p, q)
                metrics["F"][row, column] = qm.fidelity(rho)
                metrics["EoF"][row, column] = qm.eof(rho)
                metrics["QD"][row, column] = qm.discord(rho, meas_on=0)
                metrics["QDB"][row, column] = qm.discord(rho, meas_on=1)
        for key, value in {"p": primary, "q": secondary, **metrics}.items():
            sweeps[f"{name}_{key}"] = value
        print(f"{name}: computed {primary.size * secondary.size} states", flush=True)
    return sweeps
