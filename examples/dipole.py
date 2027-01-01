"""Impedance, fields and heat of a strip dipole"""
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
print(heat, s.flux(E, H))
