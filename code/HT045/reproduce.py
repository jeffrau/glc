"""Equal-time Pauli correlations in the spin-half XY magnet, K = βJ."""
import glc
import json
from math import sqrt

data = {}
for name, vector in [("square", [0, 1]), ("triangle", [0.5, sqrt(3)/2])]:
    cell = glc.unit_cell([1, 0], vector)
    cell.add_site([0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2,0,0],[0,-2,0],[0,0,0]])
    c = glc.high_temperature(model, order=8, limits=dict(max_clusters=8_000_000))
    c.add_static_structure_factor({"x": glc.spin([2,0,0])})
    data[name] = c.run(threads=3).to_dict()["static_structure"]["covariance"]
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
