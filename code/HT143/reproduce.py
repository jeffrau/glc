"""Herbertsmithite. Intrinsic kagome susceptibility in the high-temperature fit window."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1,0,0], [.5,sqrt(3)/2,0], [0,0,3], dimension=2,
                     coordinates="fractional")
a, b, c = cell.add_site([0,0]), cell.add_site([.5,0]), cell.add_site([0,.5])

model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)  # Express T in units of J.
# Kagome order eleven exceeds the 100,000 cluster default.
calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational",
                            limits=dict(max_clusters=3_000_000))
calc.add_expectation("z", glc.spin("z"))
calc.add_susceptibility("z")
data = calc.run(threads=8).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
