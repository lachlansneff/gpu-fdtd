# Accuracy

Mismatch below means `|(Za-Zb)/(Za+Zb*)|`, the reflection between two impedances. 0.05 is a small error: 0.25% of the power. References are plain fine grids (1 to 4 million cells) extrapolated to zero cell growth. They use the same 0.1 mm cells on the antenna itself, so they don't include the error of those cells. Halving them moved the tag's impedance by 0.035 and the board's by 0.06 near 2.4 GHz.

## The length correction

Cells grow in proportion to the distance from the detail, with slope `g`. A difference across such a cell misjudges the slope of a field that falls off with distance, by a share proportional to the square of the local growth rate `s`, however small the cells are to start with. For a field falling as r^-p the share is `(p+1)(p+2)/24 * s^2`: 0.16 for the field at a metal edge (p=1/2), 0.25 for a line (p=1).

The solver treats each cell as longer by `kappa*s^2` when it takes differences. This costs nothing at run time and vanishes as the grid is refined. `kappa` is 0.25 outside the span of the features, where fields fall away, and 0.05 between them. Those two numbers were chosen on the cases in the table, so they are partly a fit. The dipole below is why the value between features is small: a larger one made it worse. `Sim(..., kappa=0)` turns the correction off.

Largest mismatch at 2.4, 2.45 and 2.5 GHz:

| Case | plain solver, ~0.7 M cells | this grid, no correction | this grid, corrected |
| --- | --- | --- | --- |
| tag in air | 0.056 | 0.195 | 0.017 |
| FR4 board 46 mm | 0.036 | 0.120 | 0.025 |
| metal, touching the adhesive | 0.221 | 0.216 | 0.156 |
| metal, 1 mm gap | 0.398 | 0.792 | 0.149 |
| water-like, 6 mm thick | 0.069 | 0.070 | 0.062 |
| skin-like | 0.016 | 0.033 | 0.014 |
| glass, 3 mm | 0.051 | 0.112 | 0.057 |
| FR4 board 30 mm | 0.097 | 0.321 | 0.022 |

The plain solver here is the one this project started from (growth ratio 1.25, 1.6 mm largest cell, 9 ns).

On metal the antenna's resistance is only a few ohms, so an error of half an ohm already shows as 0.1.

## Dipole

A 50 mm strip dipole resonates at 2.775 GHz with 73.4 ohm here, and at 2.823 GHz with 73.3 ohm by Hallen's equation for the equivalent round wire. On finer grids the solver goes to about 2.80 GHz; the correction makes this case slightly worse, not better.

## Stepped metal

A dipole with both arms tilted, 0.25 mm cells against 0.125 mm cells. The error of the steps alone is the difference from the flat row.

| Tilt | Resonance, 0.25 mm | Resonance, 0.125 mm | Change |
| --- | --- | --- | --- |
| flat | 5.436 GHz | 5.460 GHz | 0.4% |
| 5 deg | 5.399 | 5.444 | 0.8% |
| 10 deg | 5.364 | 5.434 | 1.3% |
| 15 deg | 5.353 | 5.431 | 1.4% |
| 30 deg | 5.391 | 5.460 | 1.3% |
| 45 deg | 5.545 | 5.607 | 1.1% |

So 0.25 mm steps read up to about 1% low in frequency compared with flat metal, and the error roughly halves with the cell size.
