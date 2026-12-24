"""Heat capacity per spin on the twelve vertices of a cuboctahedron."""
import json
from itertools import product
import glc

# Use a cell large enough that distinct copies of the molecule never interact.
cell = glc.unit_cell([6, 0, 0], [0, 6, 0], [0, 0, 6])
for point in product([-1, 0, 1], repeat=3):
    if point.count(0) == 1:
        cell.add_site(point)

heat = {}
for label, spin in [("1/2", 0.5), ("1", 1.0)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), 1)
    arithmetic = "rational" if spin == 0.5 else None
    calc = glc.high_temperature(model, order=11, symmetry=True, arithmetic=arithmetic)
    result = calc.run(threads=5 if spin == 0.5 else 4)
    heat[label] = result.to_dict()["series"]["heat_capacity_over_kB_per_site"]["coefficients"]

with open("result.json", "w") as f:
    json.dump(heat, f, allow_nan=False)
