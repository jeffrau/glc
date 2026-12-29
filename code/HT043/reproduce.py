"""Rogiers, Lookman, Betts and Elliott, Can. J. Phys. 56, 409 (1978). Spin-1/2 XY model.

Eq. [2.1] in terms of spins is
    H = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j).
Series in K = J/k_BT per site for ln Z and for the fluctuation Y of the transverse
magnetization, <(Σ_i σˣ_i)²>/N in Pauli matrices, on seven lattices. The paper goes to K¹² or K¹³.
"""
import json
from math import sqrt
import glc

# Primitive vectors, the last power of K in ln Z, and the last power in Y.
lattices = {
    "chain": ([[1]], 12, 12),
    "square": ([[1, 0], [0, 1]], 12, 12),
    "triangle": ([[1, 0], [1/2, sqrt(3)/2]], 13, 12),
    "diamond": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 12, 12),
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 12, 12),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 12, 11),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 12, 9),
}

data = {}
for name, (vectors, order_Z, order_Y) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    if name == "diamond":
        cell.add_site([1/2, 1/2, 1/2])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    # Exact marked graphs give both series through the fluctuation cutoff.
    calc = glc.high_temperature(model, order=order_Y, arithmetic="rational",
                                algorithm="abstract_graphs")
    calc.add_static_structure_factor({"x": glc.spin([2, 0, 0])})
    result = calc.run(threads=6)
    log_Z = result.log_partition()
    if order_Z > order_Y:
        # A pressure-only expansion avoids enumerating the two probe positions.
        thermal = glc.high_temperature(model, order=order_Z, arithmetic="rational",
                                       algorithm="abstract_graphs")
        log_Z = thermal.run(threads=6).log_partition()
    data[name] = {"ln Z": log_Z.coefficients_text, "Y": result.variance("x").coefficients_text}

with open("result.json", "w") as f:
    json.dump(data, f)
