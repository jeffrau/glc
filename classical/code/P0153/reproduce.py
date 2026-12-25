"""Rapaport, J. Phys. A 7, 1918 (1974), Section 3 and Appendix.

Ising model on the face-centred cubic lattice,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for the susceptibility.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of K that belong to the field,
# so 15 gives the susceptibility through K^13.
calc = ex.renormalized_high_temperature(model, order=15, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
chi = calc.run().susceptibility("spin").coefficients

with open("result.json", "w") as f:
    json.dump({"T chi": [str(c) for c in chi[1:]]}, f)
