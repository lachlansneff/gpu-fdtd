# gpu-fdtd

A fast finite-difference time-domain (FDTD) field solver for small antennas and circuits, on one NVIDIA GPU. It was written for electrically small antennas: millimetre detail, a board a few centimetres across, and whatever the board is stuck to.

On an RTX 3090 a whole simulation of a small tag antenna (167,000 cells), from geometry to impedance, takes 40 to 50 ms, or 34 ms per simulation in a batch.

## What makes it fast

1. **The fields never leave the GPU cores.** The grid is cut into about 80 blocks. Each block stays in one core's registers and on-chip memory for the whole run, and only block faces go through GPU memory. `gpufdtd/resident.cu` is compiled for each block size on first use (one to two seconds, then cached).
2. **Runs stop early.** Once the source has died, every later state follows from the one before it. That step is fitted on full-state snapshots and the rest of the ring-down is summed in closed form (`ringdown.py`).
3. **Small grids, corrected.** Cells may grow quickly away from the detail, because the main error this causes is corrected for ([docs/accuracy.md](docs/accuracy.md)).

Grids too large for the cores (above roughly 250,000 cells) run on a plain stepper with the same equations, and several times slower.

## Install

Python 3.10+ and the CUDA toolkit, whose `nvcc` is found on the path, at `/usr/local/cuda/bin`, or through the `NVCC` variable. Then `pip install -e .[cuda13]`, or `.[cuda12]` for a CUDA 12 toolkit. That adds `numpy` and the matching [CuPy](https://cupy.dev); PyTorch is not needed.

## Use

Lengths are in mm, frequencies in Hz, conductivity in S/m.

```python
import numpy as np, gpufdtd as gf

# grid lines: fine stretches as (from, to, cell), then positions that must be grid lines
x = gf.mesh(-35, 35, [(-.5, .5, .125)])
z = gf.mesh(-35, 35, [(-.25, .25, .125)])
y = gf.mesh(-60, 60, [(-.5, .5, .25)], [-25, 25], he=.25)

s = gf.Sim(x, y, z)
s.rect(-.5, .5, -25, -.5, 0)              # two metal strips in the plane z=0
s.rect(-.5, .5, .5, 25, 0)
s.port(-.5, .5, -.5, .5, 0, R=50)         # source across the gap, along y
s.run(f0=3e9)                             # the pulse covers about 0.3 to 2.2 times f0
print(s.Z([2.4e9, 2.8e9]))

s.run(f0=3e9, fields=True)                # also keep what is needed for fields
E, H, Z = s.spectrum([2.8e9])             # for 1 W accepted; shape (frequency, xyz, nx, ny, nz)
heat = s.lost_power(E)                    # W; efficiency is 1 - heat when all losses are in the model
```

`E`, `H` and the arrays `s.id`, `s.tab` and `s.sig_edge` are CuPy arrays on the GPU. `cupy.asnumpy(E)` copies one to NumPy, `torch.from_dlpack(E)` hands it to PyTorch without a copy.

Fields come from snapshots that the next run of any model overwrites, so call `spectrum()` before starting another run. `Z()` works at any time. `gf.release()` gives the GPU memory back to other programs.

### Shapes

| Call | Draws |
| --- | --- |
| `box`, `paint(inside, eps, sig)` | dielectric block; dielectric of any shape from a function of X, Y, Z. Cells cut by the surface get the volume average |
| `sheet`, `rect`, `xwall`, `ywall` | thin flat metal |
| `solid`, `metal(inside)` | metal prism; metal of any shape |
| `shell(inside, where)` | thin metal skin on a curved or tilted surface |

`eps` and `sig` can also be set cell by cell: `s.eps` and `s.sig` are arrays over cells, with centres in `s.c`, and `s.pec[axis]` marks metal edges. Change them before `build()` or `run()`.

Loss tangent `t` at frequency `f` is `sig = 2*pi*f*gf.E0*eps*t`. The conductivity is then constant over frequency.

### Run length

`run()` lengthens the run until the impedance at `check` (Hz) changes by less than `tol` when the end of the fitted stretch is left out. `s.change` holds that number and `s.T` the time used. Every retry starts again from zero, so for many similar cases pass a fixed `T` that one automatic run found, and still look at `s.change`.

### Many runs

```python
def make(w):                                          # draw one case, don't run it
    s = gf.Sim(x, y, z); ...; return s
Z = gf.sweep(make, widths, lambda s, w: s.Z([2.45e9]), T=1.5e-9)
```

`sweep` prepares the next cases while the current one steps. Every case is a full run of its own, with the same answer as outside a sweep. The second function is called straight after each run, so it can also use `spectrum()`.

## Checks

`python tests/test_solver.py` runs all of them, `python tests/speed.py` times whole runs.

- The two steppers agree on the port signal to better than 2 parts in a million.
- The answer does not depend on where the run is cut off: for run lengths from 1.4 to 4 ns it moves by less than 0.002 in reflection in air, 0.03 on skin-like material.
- Batch runs give the same answers as single ones.
- Power through a closed box plus heat equals the accepted power to within 0.5%.
- Impedance near 2.4 GHz against fine grids, in air and on glass, skin-like and water-like material and metal.
- A dipole against Hallen's integral equation, which uses no field grid.

## Limits

- Curved and tilted metal becomes steps of whole cells; see [docs/accuracy.md](docs/accuracy.md) for the size of that error.
- Metal is perfect: no copper loss.
- Materials have fixed permittivity and conductivity.
- One lumped port, along y.
- Cells are at most `hmax` (4 mm by default), which is too coarse for short wavelengths inside water-like material. Lower `hmax` when harmonics matter there.
- The correction was fitted to a few small-antenna cases. Check a new kind of problem with a finer grid (`g=.3`, then `g=.2`) before you rely on small differences.

## Licence

MIT, see [LICENSE](LICENSE).
