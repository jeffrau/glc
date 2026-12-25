"""Jou and Chen, Phys. Lett. A 43, 79 (1973). Spin-1/2 XXZ ferromagnets on cubic lattices.

    H = -2 Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j + ζ Sᶻ_i Sᶻ_j)
High-temperature series for the variance of 2Sˣ per site, through order seven in 1/T.
"""
import json
import glc

lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
# The coefficients are polynomials in ζ of degree six at most. Nine values fix them.
anisotropies = [-3, -2, -1, 0, 1, 2, 3, 0.5, -0.5]

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    data[name] = []
    for zeta in anisotropies:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, -2*zeta]])
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs")
        calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])})
        data[name].append([zeta, calc.run().variance("2Sx").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
