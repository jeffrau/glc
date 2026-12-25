"""Horwitz and Callen, Phys. Rev. 124, 1757 (1961), Eqs. (70), (74) and (81).

Ising model with arbitrary spin and exchange, Eq. (1), where the sum counts each pair twice,
    H = -Σ_{i,j} J_ij S_i S_j - gμ₀H Σ_i S_i.
The formulas are tested here for S = ±1 with nearest neighbours on the triangular lattice,
    H = -J Σ_<ij> S_i S_j - gμ₀H Σ_i S_i,  J = 2J_ij,
in powers of K = J/kT.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# Derivatives with respect to the field up to the fourth. The order counts the powers
# of 1/T that belong to the field, so 8 gives the fourth derivative through K^4.
calc = ex.renormalized_high_temperature(model, order=8, field_order=4, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
result = calc.run()

data = {
    "ln Z": [str(c) for c in result.log_partition().coefficients],
    "second derivative": [str(c) for c in result.field_derivative("spin", 2).coefficients[2:]],
    "fourth derivative": [str(c) for c in result.field_derivative("spin", 4).coefficients[4:]],
}
with open("result.json", "w") as f:
    json.dump(data, f)
