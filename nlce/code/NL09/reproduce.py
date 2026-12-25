"""Schwenke and Brenig, Z. Naturforsch. A 81, 395 (2026), arXiv:2511.15811.

The J-K-Γ model on the honeycomb lattice with S = 1/2, Eq. (1) in zero field,
    H = Σ_<ij>∥γ [J S_i·S_j + K S^γ_i S^γ_j + Γ (S^α_i S^β_j + S^β_i S^α_j)],
where γ = x, y or z is the type of the bond and α, β are the other two components.
Numerical linked cluster expansion for the energy and heat capacity in units of |K|. Order n
contains every connected cluster of n sites, up to 10.
"""
import csv
import json
import numpy as np
import glc

J, K, Gamma = -0.564, -1.0, 0.92

cell = glc.unit_cell([3/2, 3**0.5/2], [3/2, -3**0.5/2], coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([-1/3, -1/3])
model = glc.model(cell, spin=0.5)
for gamma, shift in enumerate(([1, 0], [0, 1], [0, 0])):  # x, y and z bonds
    alpha, beta = (gamma + 1) % 3, (gamma + 2) % 3
    exchange = J*np.eye(3)
    exchange[gamma, gamma] += K
    exchange[alpha, beta] = exchange[beta, alpha] = Gamma
    model.add_exchange(a, b, shift, exchange.tolist())

# Evaluate at the temperatures k_B T/|K| read from the figures.
with open("reference.csv") as f:
    T = sorted({float(row["temperature"]) for row in csv.DictReader(f)})

# Double precision is enough for these figures and faster for the thousands of clusters.
calc = glc.nlce(model, expansion=glc.sites(), order=10, temperatures=T, arithmetic="double")
result = calc.run(threads=8)

# Values per site, summed through 1 to 10 sites.
data = {"T": T, "energy": result.energy.values, "heat": result.heat_capacity().values}
with open("result.json", "w") as f:
    json.dump(data, f)
