"""Spin-one kagome antiferromagnet, Appendix A. Set the nearest-neighbor exchange J = 1."""
import json
from math import sqrt

import glc

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 1],
                     dimension=2, coordinates="fractional")
for p in ([0, 0], [0.5, 0], [0, 0.5]):
    cell.add_site(p)
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), 1)

calc = glc.high_temperature(model, order=12, algorithm="abstract_graphs", arithmetic="rational")
calc.add_expectation("z", glc.spin("z"))
calc.add_susceptibility("z")
r = calc.run(threads=6)
series = {"heat_capacity_over_kB": r.heat_capacity(), "susceptibility": r.susceptibility("z")}
with open("result.json", "w") as f:
    json.dump({k: list(v.coefficients_text) for k, v in series.items()}, f)
