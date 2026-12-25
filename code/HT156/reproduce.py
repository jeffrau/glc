"""Betts, Elliott and Ditzian, Can. J. Phys. 49, 1327 (1971). Spin-1/2 XY model in two dimensions.

    H = -2J⊥ Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J⊥ = 1,
on the triangular and square lattices. With Pauli matrices this is -(J⊥/2) Σ (σˣσˣ + σʸσʸ).
Eq. [2.1] is printed without the 1/2, but the series need it. See compare.py.
Second and fourth cumulants of M_x = Σ_i 2Sˣ_i per spin, in powers of K = J⊥/k_B T.
"""
import json
from math import sqrt
import glc

data = {}
for lattice, second_vector in [("square", [0, 1]), ("triangular", [1/2, sqrt(3)/2])]:
    cell = glc.unit_cell([1, 0], second_vector)
    cell.add_site([0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
    Mx = {"Mx": glc.spin([2, 0, 0])}

    calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor(Mx)
    data[lattice] = {"second": calc.run(threads=8).variance("Mx").coefficients_text}

    if lattice == "triangular":  # The paper gives no fourth-order series for the square lattice.
        calc = glc.high_temperature(model, order=7, arithmetic="quad")
        calc.add_cumulants(Mx, orders=[4])
        data[lattice]["fourth"] = calc.run(threads=8).cumulant("Mx", 4).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
