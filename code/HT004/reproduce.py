"""Elstner and Young, Phys. Rev. B 50, 6871 (1994), Table 1. Kagome antiferromagnet.

    H = J Σ_<ij> S_i·S_j,  spin 1/2, J = 1.
Series in β for the heat capacity (through β¹⁴) and the uniform susceptibility (through β¹³).
The table goes two orders further in both.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for r in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(r)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=14, symmetry=True, arithmetic="rational",
                            limits={"max_clusters": 12_000_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

data = {"C": [str(c) for c in result.heat_capacity().coefficients],
        "chi": [str(c) for c in result.susceptibility("Sz").coefficients]}
with open("result.json", "w") as f:
    json.dump({"kagome": data}, f)
