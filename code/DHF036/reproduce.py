"""Correlated motion of two triplets on orthogonal dimers."""
import json

import glc

cell = glc.unit_cell([2, 0, 0], [1, 1, 0], [0, 0, 3], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [0.5, 0], [0.5, 0.5], [1, -0.5])]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # Eight weak square edges per cell.

calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=3, symmetry=True)
calc.add_two_particle()
result = calc.run(threads=3)
data = result.pair_bound_series([[0, 0], [.25, 0], [.5, -.5]], mesh=12)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
