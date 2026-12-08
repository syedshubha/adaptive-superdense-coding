# Adaptive Superdense Coding

Research code for NSF EAGER award 2608182, *Enhancing the Capacity of Quantum Channel Using Information Entropy-Based Metrics guided Adaptive Purification*. The project studies quantum-correlation diagnostics, pair-preserving adaptive recovery, five-qubit error correction, and feedback control for superdense coding on noisy quantum links. [LSU project overview](https://www.lsu.edu/eng/news-stories/2026/07/farheen-nsf-award-quantum-communication.php)

The first experiment covers the diagnostic simulations in **Beyond Fidelity: Quantum-Correlation Diagnostics for Superdense Coding over Noisy Links**, by Syed Emad Uddin Shubha and Tasnuva Farheen, accepted at GOMACTech 2027. The simulations use two-qubit density matrices and product noise channels. Figure 2 describes the proposed receiver. Closed-loop receiver performance, finite-shot pilot estimation, and hardware evaluation are future project work.

## Reproduce the paper

From the repository root with Python 3.12, recreate the numerical results on a CPU. The discord optimization runs on 1,681 parameter points across four families and takes about two minutes on the verification machine.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.gomactech2027
```

For a faster run, use the archived correlation sweep to regenerate the plot, reconstruct Table I, and recompute the dense-coding targets and Table II.

```sh
python -m experiments.gomactech2027 --replay --output-dir results/replay
```

To build the receiver schematic separately, use a LaTeX installation with the `standalone` and TikZ packages.

```sh
mkdir -p results/gomactech2027
pdflatex -interaction=nonstopmode -halt-on-error -jobname=figure_2 \
  -output-directory=results/gomactech2027 \
  experiments/gomactech2027/receiver_schematic.tex
```

## Outputs

The default output directory is `results/gomactech2027/`.

| Paper result | Generated files | Contents |
| --- | --- | --- |
| Figure 1 | `figure_1.pdf`, `figure_1.png`, `families.npz` | Fidelity, entanglement of formation (EoF), and directional quantum discord on all four noise grids |
| Table I | `table_1.csv` | Nine equal-fidelity examples reconstructed as density matrices |
| Table II | `table_2.csv`, `targets.npz` | Full-precision in-sample and held-out-family quadratic fits for the ensemble Holevo information |
| Numerical checks | `diagnostics.json` | Thermal fidelity degeneracy, directional discord, agreement with the Bell-diagonal discord formula, and the fixed Bell decoder's success probability |
| Figure 2 | `figure_2.pdf` | Standalone TikZ receiver schematic |

The Python command verifies all Table I and II entries at the paper's displayed precision. The full run also checks the regenerated sweep and dense-coding targets against the archived arrays. The replay checks the regenerated targets. [Reference data and array conventions](experiments/gomactech2027/reference/README.md)
