"""Ferer, Aidinejad and Velgakis, J. Appl. Phys. 55, 2438 (1984), Eqs. (2) and (3).

Classical XY model on the triangular lattice: three-component spins with
    -βH = K Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  K = J/kT.
The spins here have length one. The paper uses length √3 (see compare.py).
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_spin(3))
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, -1, 0], [0, 0, 0]])

calc = ex.renormalized_high_temperature(model, order=13, arithmetic="rational")
log_Z = calc.run().log_partition().coefficients
data = {"log Z": [str(c) for c in log_Z]}

with open("result.json", "w") as f:
    json.dump(data, f)
