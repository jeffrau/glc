"""Hutak et al., preprint ICMP-26-03E (2026), Eq. (A1). Spin-one kagome antiferromagnet.

    H = J Σ_<nm> S_n·S_m  over nearest neighbours, J = 1.
Heat capacity and susceptibility per site in powers of β, through β¹¹, as exact fractions.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for position in [[0, 0], [1/2, 0], [0, 1/2]]:
    cell.add_site(position)
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), 1)

# The susceptibility through β¹¹ needs order 12. For spin one, exact fractions are available
# with the abstract graph solver.
calc = glc.high_temperature(model, order=12, algorithm="abstract_graphs", arithmetic="rational")
calc.add_expectation("z", glc.spin("z"))
calc.add_susceptibility("z")
result = calc.run(threads=8)

data = {"heat_capacity_over_kB": result.heat_capacity().coefficients_text,
        "susceptibility": result.susceptibility("z").coefficients_text}
with open("result.json", "w") as f:
    json.dump(data, f)
