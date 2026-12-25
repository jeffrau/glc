"""Khuntia et al., Nat. Phys. 16, 469 (2020), Supplementary Information, section SI.4.

Herbertsmithite, ZnCu3(OH)6Cl2, as a spin-1/2 antiferromagnet on the kagome lattice,
    H = J Σ_<ij> S_i·S_j.
High-temperature series for the zero-field susceptibility per spin.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for position in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(position)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# The order counts two powers of 1/T that belong to the field, so 11 gives Tχ through (J/T)⁹.
# The paper goes to (J/T)¹⁸.
calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational")
calc.add_expectation("Sz", glc.spin("z"))
calc.add_susceptibility("Sz")
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"chi": result.susceptibility("Sz").coefficients_text}, f)
