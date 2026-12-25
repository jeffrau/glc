"""Kramers and Wannier, Phys. Rev. 60, 263 (1941), Eqs. (41), (43) and (45).

Ising model on the square lattice. Reversing one spin in the ordered state costs 4J, so
    H = -(J/2) Σ_<ij> μ_i μ_j,  μ = ±1,  K = J/2kT.
High-temperature series in K for ln Z per spin.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)  # Energy in units of J/2.

# Through K^12. Eq. (41) stops at K^8, and Eqs. (43) and (45) need K^10.
calc = ex.renormalized_high_temperature(model, order=12, arithmetic="rational")
log_Z = calc.run().log_partition().coefficients

with open("result.json", "w") as f:
    json.dump({"log Z": [str(c) for c in log_Z]}, f)
