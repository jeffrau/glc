"""Maple-leaf S=½, Table I. Heat capacity and uniform susceptibility in βJ."""
import json
from math import sqrt

import glc

# Depleted triangular lattice. The supercell translations are (2,1) and (−1,3).
h = sqrt(3)/2
cell = glc.unit_cell([2.5, h], [0.5, 3*h])
for u, v in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2)]:
    cell.add_site([u + v/2, v*h])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# Even after symmetry reduction, thermal order eleven exceeds 100,000 clusters.
calc = glc.high_temperature(model, order=11, symmetry=True, limits=dict(max_clusters=5_000_000))
calc.add_observable("mz", glc.spin("z"))  # Uniform z susceptibility.
result = calc.run(threads=4)
data = dict(heat=result.heat_capacity().coefficients,
            chi=result.susceptibility("mz").coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
