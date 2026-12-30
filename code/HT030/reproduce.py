"""Misguich and Bernu, Phys. Rev. B 71, 014417 (2005). Kagome antiferromagnet.

    H = 2 Σ_<ij> S_i·S_j,  spin 1/2, Eq. (1).
High-temperature series for ln Z through β¹⁵, and from it the entropy per spin s as a power
series in the energy per spin e (Fig. 2). e = 0 at infinite temperature.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for r in [[0, 0], [1/2, 0], [0, 1/2]]:
    cell.add_site(r)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 2)

# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=15, symmetry=True, arithmetic="rational",
                            limits={"max_clusters": 40_000_000})
log_Z = calc.run(threads=8).log_partition().to_numeric()

with open("result.json", "w") as f:
    json.dump({"ln Z": log_Z.coefficients, "s(e)": glc.entropy_energy_series(log_Z).coefficients}, f)
