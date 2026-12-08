"""Reproduce and verify the accepted GOMACTech 2027 numerical results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .dense_coding import dense_coding_targets, make_table_two
from .plot import make_figure_one
from .sweep import sweep_families
from .table_one import make_table_one, paper_diagnostics
from .verify import compare_arrays, verify_paper


REFERENCE = Path(__file__).resolve().parent / "reference"


def _load_arrays(name):
    with np.load(REFERENCE / name, allow_pickle=False) as data:
        return dict(data)


def _write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="reuse the archived correlation sweep")
    parser.add_argument("--output-dir", type=Path, default=Path("results/gomactech2027"))
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.is_relative_to(REFERENCE):
        parser.error("Choose an output directory outside the archived references.")

    reference_sweeps = _load_arrays("families.npz")
    sweeps = reference_sweeps if args.replay else sweep_families()
    targets = dense_coding_targets(sweeps)
    table_one, table_two = make_table_one(), make_table_two(targets)
    diagnostics = paper_diagnostics(sweeps, targets)
    verify_paper(table_one, table_two, diagnostics)
    if not args.replay:
        diagnostics["sweep_max_abs_error_vs_archive"] = compare_arrays(sweeps, reference_sweeps)
    diagnostics["targets_max_abs_error_vs_archive"] = compare_arrays(targets, _load_arrays("targets.npz"))
    diagnostics["mode"] = "replay" if args.replay else "fresh"

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "families.npz", **sweeps)
    np.savez(output_dir / "targets.npz", **targets)
    _write_table(output_dir / "table_1.csv", table_one)
    _write_table(output_dir / "table_2.csv", table_two)
    make_figure_one(sweeps, output_dir)
    (output_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Verified both paper tables and numerical diagnostics. Results: {output_dir}")


if __name__ == "__main__":
    main()
