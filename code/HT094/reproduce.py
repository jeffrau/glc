"""Domb and Sykes, Proc. Phys. Soc. B 69, 486 (1956). Spin-1/2 Heisenberg ferromagnet.

    H = -2J Σ_<ij> S_i·S_j,  J = 1,
on six lattices. High-temperature series for the susceptibility per spin, through order six
in J/kT beyond the Curie law.
"""
import json
from math import sqrt
import glc

lattices = {
    "line":   [[1]],
    "square": [[1, 0], [0, 1]],
    "tri":    [[1, 0], [1/2, sqrt(3)/2]],
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc":    [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -2)
    # The order counts two powers of β that belong to the field.
    calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_observable("Sz", glc.spin("z"))
    data[name] = calc.run().susceptibility("Sz").coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
