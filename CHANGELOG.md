# Changes

## 0.2.0

- **Ring-down fit:** modes below the rounding noise of the snapshots are now dropped (`ringdown.TOL`, 1e-4 instead of 1e-6). Before, the impedance could jump by several percent with a small change of run length next to skin-like material or metal (18% in the worst case seen). Repeat such runs made with 0.1.x.
- **Batches:** `sweep()` prepares the next simulations while the current one steps.
- **Inner loop:** 24% to 61% fewer cycles per step. Measured on an RTX 3090, 1.5 ns runs, whole simulations in ms (two rounds; single runs are medians of 8, batches are averages over 24):

| Grid | 0.1.1 | 0.2.0 | 0.2.0 in a batch |
| --- | --- | --- | --- |
| tag, 167,000 cells | 54 / 47 | 47 / 47 | 34 / 34 |
| 30 mm board, 147,000 cells | 57 / 48 | 46 / 46 | 33 / 35 |
| tag, finer grid, 231,000 cells | 99 / 98 | 46 / 51 | 43 / 44 |

## 0.1.1

- One shared snapshot buffer, so that changing grid sizes don't fill the GPU memory; fields of an overwritten run are refused.
