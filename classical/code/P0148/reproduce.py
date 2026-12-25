"""Rushbrooke and Eve, J. Math. Phys. 3, 185 (1962), Eqs. (6), (8), (9), (11), (12) and Section 4.

Ising model on the simple cubic lattice, where an unlike pair of neighbours costs energy w,
    H = -(w/2) Σ_<ij> σ_i σ_j,  σ = ±1,  K = w/2kT.
High-temperature series in K for ln Z per site.
The counts of noncrossing polygons come from the same series for unit vectors
with d = 1 to 11 components, continued to d = 0 (see compare.py).
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])

def log_Z(spin, order):
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), -1)  # Energy in units of w/2.
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    return [str(c) for c in calc.run(threads=8).log_partition().coefficients]

# The paper goes to K^14 for the Ising model and to polygons of 16 bonds.
data = {"ising": log_Z(glc.classical_ising(), 18),
        "vectors": {d: log_Z(glc.classical_spin(d), 10) for d in range(1, 12)}}

with open("result.json", "w") as f:
    json.dump(data, f)
