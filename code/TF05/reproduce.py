"""Oitmaa, Hamer and Zheng, J. Phys. A 24, 2863 (1991), Table 1.

Ising model in a transverse field on the square, triangular and honeycomb lattices, Eq. (1),
    H = ¼ Σ_<ij> (1 - σᶻ_i σᶻ_j) + λ Σ_i σˣ_i + (h/2) Σ_i σᶻ_i,
with Pauli matrices σ. Expanded in λ at h = 0 about the state with every σᶻ = 1. The series
are in x = λ², because a half turn about z reverses the sign of λ. Ground-state energy,
magnetization, susceptibility to h and gap.
"""
import json
from math import sqrt
import glc

# Highest power of λ, twice that of x, for the energy and magnetization, the susceptibility
# and the gap. The paper goes to 26, 22 and 28 on the square, triangular and honeycomb
# lattices, and to 20, 18 and 20 for the gap.
orders = {"square": (20, 16, 16), "tri": (20, 14, 14), "honey": (22, 18, 10)}
vectors = {"square": [0, 1], "tri": [1/2, sqrt(3)/2], "honey": [1/2, sqrt(3)/2]}

data = {}
for lattice, (order_EM, order_chi, order_gap) in orders.items():
    cell = glc.unit_cell([1, 0], vectors[lattice], coordinates="fractional")
    cell.add_site([0, 0])
    if lattice == "honey":
        cell.add_site([1/3, 1/3])
    # With S = σ/2 the exchange is -Sᶻ_i Sᶻ_j and the transverse field is 2λ. GLC expands in
    # the transverse field, so λ is set to one. Its sign plays no role. The constant ¼ per
    # bond is added in compare.py.
    model = glc.model(cell, spin=0.5, field=[2, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])

    # Large contributions of single clusters cancel, which costs digits. Quadruple precision
    # keeps the twelve printed ones.
    options = dict(axes=[[0, 0, 1]]*len(cell.sites), algorithm="sites", symmetry=True,
                   arithmetic="quad")

    calc = glc.ising(model, order=order_EM, **options)
    calc.add_observable("M", glc.spin("z"))
    result = calc.run(threads=8)
    energy, moment = result.energy.coefficients, result.expectation("M").coefficients

    calc = glc.ising(model, order=order_chi, **options)
    calc.add_static_response(glc.spin("z"))
    chi = calc.run(threads=8).static_response().susceptibility.coefficients

    calc = glc.ising(model, order=order_gap, **options)
    calc.add_excitations()
    # One series for each excitation at zero momentum, two on the honeycomb lattice.
    gap = [branch["energy"] for branch in calc.run(threads=8).branches([0, 0])]

    data[lattice] = {"E": energy, "M": moment, "chi": chi, "gap": gap}

with open("result.json", "w") as f:
    json.dump(data, f)
