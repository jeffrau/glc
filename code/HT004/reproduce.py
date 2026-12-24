"""Kagome Heisenberg antiferromagnet, Table 1. Heat and susceptibility in βJ."""
import json
from math import sqrt

import glc

cell = glc.unit_cell([1, 0], [0.5, sqrt(3)/2], coordinates="fractional")
for p in ([0, 0], [0.5, 0], [0, 0.5]):
    cell.add_site(p)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# The kagome order-14 response needs more than the default 100,000 clusters.
calc = glc.high_temperature(model, order=14, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=12_000_000))
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=6)
data = dict(C=r.heat_capacity().coefficients,
            chi=r.susceptibility("z").coefficients)

with open("result.json", "w") as f:
    json.dump({"kagome": data}, f, default=str)
