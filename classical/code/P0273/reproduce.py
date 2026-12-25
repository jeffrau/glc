"""Shender, J. Phys. C 13, L339 (1980), Table 1. Magnet with random anisotropy axes.

With infinite anisotropy each spin points along its own axis ξ_i, Eq. (2),
    H = -V Σ_<ij> (ξ_i·ξ_j) σ_i σ_j,  σ = ±1,  K = V/T.
The axes are independent and uniform over directions in three dimensions. Reversing ξ_i
together with σ_i changes nothing, so the paper's hemisphere of axes gives the same result.

GLC gives log Z for the Ising model with all axes parallel, H = -V Σ_<ij> σ_i σ_j.
Its series lists the closed loops of the lattice. The average over the axes of each
kind of loop is taken in compare.py.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

lattices = {
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
    "sq": [[1, 0], [0, 1]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    calc = ex.renormalized_high_temperature(model, order=7, arithmetic="rational")
    data[name] = [str(c) for c in calc.run().log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
