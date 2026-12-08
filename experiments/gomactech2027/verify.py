"""Compare the regenerated outputs with archived arrays and the accepted tables."""

import numpy as np


TABLE_ONE_COLUMNS = ("fidelity", "eof", "discord_b_given_a", "discord_a_given_b")
TABLE_ONE = (
    ("0.25", "0.00", "0.00", "0.00"),
    ("0.25", "0.35", "0.19", "0.19"),
    ("0.375", "0.00", "0.20", "0.00"),
    ("0.375", "0.00", "0.00", "0.20"),
    ("0.50", "0.00", "0.00", "0.00"),
    ("0.50", "0.00", "0.13", "0.13"),
    ("0.50", "0.26", "0.32", "0.25"),
    ("0.52", "0.30", "0.35", "0.28"),
    ("0.52", "0.01", "0.15", "0.15"),
)
TABLE_TWO = (
    ("0.871", "0.872", "0.991", "0.984", "0.866", "0.817", "0.975", "0.934"),
    ("0.744", "0.766", "0.993", "0.998", "0.721", "0.546", "0.827", "0.735"),
    ("0.975", "0.971", "1.000", "1.000", "0.937", "0.934", "0.848", "0.974"),
)
TOLERANCES = {"EoF": 1e-7, "E": 1e-7, "QD": 1e-6, "QDB": 1e-6, "D": 1e-6}


def compare_arrays(result, reference):
    if result.keys() != reference.keys():
        raise ValueError("Generated and reference arrays have different keys")
    max_errors = {}
    for key in result:
        array, expected = result[key], reference[key]
        if array.shape != expected.shape:
            raise ValueError(f"{key}: generated shape {array.shape} != {expected.shape}")
        tolerance = TOLERANCES.get(key.rsplit("_", 1)[-1], 1e-12)
        np.testing.assert_allclose(array, expected, atol=tolerance, rtol=0, equal_nan=False, err_msg=key)
        max_errors[key] = float(np.max(np.abs(array - expected)))
    return max_errors


def _check_rounded(value, expected, label):
    places = len(expected.partition(".")[2])
    actual = f"{value:.{places}f}"
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def verify_paper(table_one, table_two, diagnostics):
    for row, expected in zip(table_one, TABLE_ONE, strict=True):
        for column, value in zip(TABLE_ONE_COLUMNS, expected, strict=True):
            _check_rounded(row[column], value, f"Table I, {row['case']}, {column}")

    for row, expected in zip(table_two, TABLE_TWO, strict=True):
        columns = (key for key in row if key != "predictors")
        for column, value in zip(columns, expected, strict=True):
            _check_rounded(row[column], value, f"Table II, {row['predictors']}, {column}")

    thermal = diagnostics["thermal_damping"]
    np.testing.assert_array_less(thermal["max_fidelity_error_vs_closed_form"], 1e-12)
    np.testing.assert_array_less(thermal["max_abs_discord_gap_at_n_half"], 1e-6)
    np.testing.assert_array_less(diagnostics["max_abs_discord_error_vs_bell_diagonal_formula"], 1e-6)
    for example, holevo in zip(thermal["examples"], ("0.50", "0.30"), strict=True):
        _check_rounded(example["fidelity"], "0.524", "Thermal fidelity")
        _check_rounded(example["holevo_bits"], holevo, "Thermal Holevo information")
    for family in diagnostics["families"].values():
        np.testing.assert_array_less(family["max_abs_decoder_success_minus_fidelity"], 1e-12)
