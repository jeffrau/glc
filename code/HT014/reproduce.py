"""Honeycomb Kitaev–Heisenberg model, Series1.dat. Per-spin log Z and χₓ."""
import json
from math import sqrt

import glc

h = sqrt(3)/2
cell = glc.unit_cell([h, 1.5], [-h, 1.5], [0, 0, 1], dimension=2, coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])
model = glc.model(cell, spin=0.5)
for axis, shift in enumerate(([0, 0], [-1, 0], [0, -1])):
    j = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    j[axis][axis] += 1  # K=1 on the x, y or z link in addition to Heisenberg J=1.
    model.add_exchange(a, b, shift, j)

# Thermal order 13 exceeds the default 100,000 cluster orbits.
calc = glc.high_temperature(model, order=13, symmetry=True, limits=dict(max_clusters=3_000_000))
calc.add_observable("mx", glc.spin("x"))
result = calc.run(threads=4)
data = dict(log_z=result.log_partition().coefficients,
            chi=result.susceptibility("mx").coefficients)

with open("result.json", "w") as f:
    json.dump({"heisenberg_kitaev_honeycomb": data}, f, indent=2, allow_nan=False)
