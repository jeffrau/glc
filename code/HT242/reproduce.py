"""Honeycomb Ising representation of the phase XI loop gas."""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])
m = glc.model(cell, spin=.5)
for shift in ([0, 0], [-1, 0], [0, -1]):
    m.add_exchange(a, b, shift, [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
calc = glc.high_temperature(m, order=12, algorithm="abstract_graphs", arithmetic="rational")
with open("result.json", "w") as f:
    json.dump(calc.run(threads=4).log_partition(per="cell").coefficients_text, f)
