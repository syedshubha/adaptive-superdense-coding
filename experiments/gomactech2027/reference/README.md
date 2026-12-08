# GOMACTech 2027 reference data

These NumPy archives contain numerical simulation results from the paper's original four-family runs. `families.npz` preserves the four published families' arrays from the original sweep. `targets.npz` is the original dense-coding output. The data are deterministic and require no credentials or hardware access.

| Fig. 1 panel | Array prefix | Primary parameter `p` | Secondary parameter stored as `q` | Points |
| --- | --- | --- | --- | --- |
| (a) | `DEP_PD` | Depolarization on A, 0 to 1 | Dephasing strength on B, 0.1 to 1 | 410 |
| (b) | `BF_PF` | Bit-flip probability on A, 0 to 0.5 | Phase-flip probability on B, 0.05 to 0.5. Plotted dephasing strength is twice this value. | 410 |
| (c) | `GAD` | Amplitude damping on A, 0 to 1 | Bath excitation N, 0 to 0.5. Plotted color scale uses 2N. | 451 |
| (d) | `AD_DEP` | Amplitude damping on A, 0 to 1 | Depolarization on B, 0.1 to 1 | 410 |

In `families.npz`, each prefix has one-dimensional `p` and `q` grids and two-dimensional `F`, `EoF`, `QD`, and `QDB` arrays indexed by `[q_index, p_index]`. `QD` is discord with A measured, and `QDB` is discord with B measured.

In `targets.npz`, `F`, `E`, and `D` are the flattened `F`, `EoF`, and `QD` arrays in row-major order. `chi` is the Holevo information in bits for the uniform Pauli ensemble after transmission, and `ps` is the fixed Bell-measurement decoder's mean success probability in the same order.

Archive comparisons use absolute tolerances of `1e-7` for EoF, `1e-6` for discord, and `1e-12` for the remaining arrays. The discord tolerance matches the paper's Bell-diagonal cross-check precision.
