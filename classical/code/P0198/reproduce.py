"""Sykes and Hunter, J. Phys. A 7, 1589 (1974), Eq. (3.4).

Ising model without a field, with the same exchange on every bond,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series for ln Z per site in powers of K = J/kT through K⁶,
on the square, simple cubic and triangular lattices.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

lattices = {  # primitive vectors
    "square": [[1, 0], [0, 1]],
    "simple cubic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "triangular": [[1, 0], [1/2, sqrt(3)/2]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    calc = ex.renormalized_high_temperature(model, order=6, arithmetic="rational")
    # The constant term leaves out ln 2.
    data[name] = [str(c) for c in calc.run().log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
