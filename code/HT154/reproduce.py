"""Ditzian and Betts, Phys. Lett. A 32, 152 (1970). Spin-1/2 XY model on the fcc lattice.

    H = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J = 1.
The paper does not write H out. This is Eq. (1) of Ditzian, Phys. Lett. A 34, 409 (1971).
Fourth cumulant of M_x = Σ_i 2Sˣ_i per spin, in powers of K = J/k_B T through K⁶.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

# The fcc lattice has more than the default limit of 100,000 clusters at this order.
calc = glc.high_temperature(model, order=6, arithmetic="quad", limits={"max_clusters": 12_000_000})
calc.add_cumulants({"Mx": glc.spin([2, 0, 0])}, orders=[4])
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"fcc": result.cumulant("Mx", 4).coefficients}, f)
