"""Singh and Oitmaa, Phys. Rev. B 96, 144414 (2017). Kitaev-Heisenberg model on the honeycomb lattice.

    H = J Σ_<ij> S_i·S_j + K Σ_<ij>α Sᵅ_i Sᵅ_j,  spin 1/2,
with α = x, y or z for the three directions of the bonds. High-temperature series at J = K = 1
for ln Z per spin through β¹³ and the uniform susceptibility along x through β¹².
"""
import json
from math import sqrt
import numpy as np
import glc

J, K = 1, 1

# Bonds have length one. The primitive vectors are (±√3/2, 3/2).
cell = glc.unit_cell([sqrt(3)/2, 3/2], [-sqrt(3)/2, 3/2], coordinates="fractional")
a = cell.add_site([0, 0])
b = cell.add_site([1/3, 1/3])
model = glc.model(cell, spin=0.5)
for alpha, neighbour in enumerate([[0, 0], [-1, 0], [0, -1]]):
    exchange = J*np.eye(3)
    exchange[alpha, alpha] += K
    model.add_exchange(a, b, neighbour, exchange.tolist())

# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=13, symmetry=True, limits={"max_clusters": 3_000_000})
calc.add_observable("Sx", glc.spin("x"))
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"log_partition": result.log_partition().coefficients,
               "susceptibility": result.susceptibility("Sx").coefficients}, f)
