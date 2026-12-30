"""Elstner, Singh and Young (1993), Table I. Triangular antiferromagnet, J = 1."""
import glc
import json
from math import sqrt

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(model, order=13, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"s": glc.spin("z")})
result = calc.run(threads=10)
pairs = result.connected_correlations("s", "s")

# Conservation of total spin along z gives χ = β S(0), one extra power of β.
with open("result.json", "w") as f:
    json.dump({"pairs": [[d, list(map(str, row))] for d, row in pairs.items()],
               "chi": ["0", *result.variance("s").coefficients_text],
               "energy": result.energy.coefficients_text}, f)
