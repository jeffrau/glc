"""Wood and Rushbrooke, Proc. Phys. Soc. A 70, 765 (1957). Spin-1 ferromagnet on eight lattices.

    H = -2J Σ_<ij> S_i·S_j - gβH Σ_i Sᶻ_i,  S = 1,
with β the Bohr magneton. High-temperature series with J = 1 for the zero-field susceptibility
of Sᶻ per site, through order five in J/kT.
"""
import json
from math import sqrt
import glc

triangular = [[1, 0], [1/2, sqrt(3)/2]]
fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
# Primitive vectors, and positions of the spins in units of them.
lattices = {
    "line":    ([[1]], [[0]]),
    "hc":      (triangular, [[0, 0], [1/3, 1/3]]),  # honeycomb
    "square":  ([[1, 0], [0, 1]], [[0, 0]]),
    "tri":     (triangular, [[0, 0]]),
    "diamond": (fcc, [[0, 0, 0], [1/4, 1/4, 1/4]]),
    "sc":      ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]]),
    "bcc":     ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]]),
    "fcc":     (fcc, [[0, 0, 0]]),
}
data = {}
for name, (vectors, positions) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    for r in positions:
        cell.add_site(r)
    model = glc.model(cell, spin=1)
    model.add_exchange(glc.neighbours(cell), -2)
    # The order counts two powers of 1/kT that belong to the field.
    calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
    calc.add_observable("Sz", glc.spin("z"))
    data[name] = calc.run().susceptibility("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
