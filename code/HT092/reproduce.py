"""Brown and Luttinger, Phys. Rev. 100, 685 (1955). Heisenberg ferromagnet with spin 1/2 to 3.

    H = -2J Σ_<ij> S_i·S_j - gβH_0 Σ_i Sᶻ_i, Eq. (1),
with β the Bohr magneton. High-temperature series with J = 1 for the zero-field susceptibility
of Sᶻ per atom, through order four in J/kT.
"""
import json
from math import sqrt
import glc

lattices = {
    "square": [[1, 0], [0, 1]],            # the paper's quadratic layer
    "tri":    [[1, 0], [1/2, sqrt(3)/2]],  # the paper's hexagonal layer, with six neighbours
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc":    [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for spin in [0.5, 1, 1.5, 2, 2.5, 3]:
        model = glc.model(cell, spin=spin)
        model.add_exchange(glc.neighbours(cell), -2)
        # The order counts two powers of 1/kT that belong to the field.
        calc = glc.high_temperature(model, order=6)
        calc.add_observable("Sz", glc.spin("z"))
        data[f"{name},{spin}"] = calc.run(threads=8).susceptibility("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
