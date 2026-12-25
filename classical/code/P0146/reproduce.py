"""Domb and Sykes, J. Math. Phys. 2, 63 (1961), Appendix, simple cubic lattice.

Ising model,
    H = -J Σ_<ij> σ_i σ_j,  σ = ±1.
High-temperature series in K = J/kT for the susceptibility.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of K that belong to the field,
# so 14 gives the susceptibility through K^12. The paper stops at order 11.
calc = ex.renormalized_high_temperature(model, order=14, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
chi = calc.run().susceptibility("spin").coefficients

with open("result.json", "w") as f:
    json.dump({"T chi": [str(c) for c in chi[1:]]}, f)
