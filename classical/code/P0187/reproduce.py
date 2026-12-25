"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 2. Ising model.

    H = -J Σ_<ij> σ_i σ_j - h Σ_i σ_i,  σ = ±1
High-temperature series in K = J/kT for ln Z and the susceptibility on the triangular lattice,
Eqs. (2.8), (2.18) and (2.35), and for the susceptibility on the simple cubic lattice, Eq. (2.19).
Low-temperature series for ln Z on the triangular lattice, Eqs. (2.25) and (2.26), in
u = exp(-4K) and μ = exp(-2h/kT).
"""
import json
from math import log, sqrt
import numpy as np
import glc
import glc.experimental as ex

triangular = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
site = triangular.add_site([0, 0])
cubic = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cubic.add_site([0, 0, 0])

data = {}
# The order counts two powers of 1/T that belong to the field, so the susceptibility reaches
# K⁶ and K¹⁵, as in the book.
for name, cell, order in [("tri", triangular, 8), ("sc", cubic, 17)]:
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    data[name] = {"ln Z": [str(c) for c in result.log_partition().coefficients],
                  "T chi": [str(c) for c in result.susceptibility("σ").coefficients[1:]]}

# Low temperature. By Eq. (2.22), n overturned spins with r bonds between them have the weight
# (μu³)ⁿ u⁻ʳ. This is a lattice gas with a weight z = μu³ for every overturned spin (occupied
# site) and t = 1/u for every pair of neighbours, so that
#     (1/N) ln Z = 3K + h/kT + (1/N) ln Z_gas(z, t).
# A cluster of s sites first contributes at zˢ. Clusters of up to four sites therefore give
# the terms with up to four overturned spins, as in the book.
occupied = np.diag([0, 1])
data["gas"] = []
# At zⁿ with n ≤ 4, ln Z_gas is a polynomial in t of degree five at most. Six values of t fix it.
for t in [0.5, 1, 1.5, 2, 2.5, 3]:
    for z in np.linspace(0.01, 0.06, 12):
        state = glc.local_space(-log(z)*occupied, {"n": occupied})
        gas = glc.model(triangular, sites={site: state})
        gas.add_product(glc.neighbours(triangular), "n", "n", -log(t))
        ln_Z = glc.nlce(gas, order=4, betas=1).run().log_partition(per="cell")
        # The contributions of clusters with 1, 2, 3 and 4 sites.
        data["gas"].append([t, z, [w for w, in ln_Z.increments]])

with open("result.json", "w") as f:
    json.dump(data, f)
