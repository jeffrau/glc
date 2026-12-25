"""Betts, Physica 86-88B, 556 (1977), Eq. (6). Spin-1/2 XY model on the simple cubic lattice.

Eq. (1) of the paper with S = 1/2 and J∥ = 0 is
    H = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j).
The specific heat in powers of K = J/k_B T through K¹⁰. J = 1.
"""
import json
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

result = glc.high_temperature(model, order=10, symmetry=True).run()

with open("result.json", "w") as f:
    json.dump({"C": result.heat_capacity().coefficients}, f)
