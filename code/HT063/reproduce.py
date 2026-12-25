"""Elstner, Singh and Young, Phys. Rev. Lett. 71, 1629 (1993). Triangular-lattice antiferromagnet.

    H = Σ_<ij> S_i·S_j,  spin 1/2, Eq. (1).
High-temperature series in β = 1/T, per site. At the ordering wave vector Q, the corner of the
Brillouin zone, through β⁷:
    S(Q) = Σ_j <Sᶻ_i Sᶻ_j> exp[iQ·(R_i - R_j)],
    ξ² = Σ_j (R_i - R_j)² <Sᶻ_i Sᶻ_j> exp[iQ·(R_i - R_j)] / (4 S(Q)).
Through β¹⁰: the uniform susceptibility χ = β Σ_j <Sᶻ_i Sᶻ_j> and the energy E.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
Q = [2/3, 1/3]  # in reciprocal lattice vectors

calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
calc.add_static_structure_factor({"Sz": glc.spin("z")}, momenta=[Q])
result = calc.run()
data = {"S(Q)": result.static_structure_factor("Sz", momentum=Q).coefficients,
        "xi^2": result.correlation_length_squared("Sz", momentum=Q).coefficients}

# χ and E through βⁿ take order n + 1: ln Z contains βχh²/2, and E = -∂ln Z/∂β.
# The integers at β¹⁰ need exact fractions.
calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational")
calc.add_observable("Sz", glc.spin("z"))
result = calc.run()
data["chi"] = result.susceptibility("Sz").coefficients_text
data["E"] = result.energy.coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
