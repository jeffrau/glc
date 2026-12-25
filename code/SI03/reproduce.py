"""Wentworth and Wang, J. Phys.: Condens. Matter 1, 3349 (1989), Table 2. Specific heat of the
spin-1 ferromagnet on the fcc lattice.

    H = -J Σ_ij S_i·S_j - D Σ_i (Sᶻ_i)²,  z = 12 neighbours.
The sum counts each bond twice, so a bond carries -2J. The paper expands in βJ at fixed
temperature and fixed D/2zJ = 0.1. Above the ordering temperature <Sᶻ> = 0.

Put 2zJ = 1 and multiply the exchange by λ, so that each bond carries -λ/12. GLC gives the
full specific heat at chosen values of λ, and compare.py takes the powers of λ from a fit.
The terms through λ⁶ need clusters of up to six spins: the single-spin average of S is zero,
so every spin in a term must belong to at least two of its six exchange factors.
"""
import json
from numpy.polynomial.chebyshev import chebpts1
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
site = cell.add_site([0, 0, 0])
_, _, Sz = glc.spin_components()

# The ten temperatures of Table 2 above the transition, kT/2zJ.
temperatures = [0.55, 0.58, 0.62, 0.66, 0.70, 0.76, 0.82, 0.88, 0.96, 1.04]

data = {"T": temperatures, "λ_max": 0.96, "samples": []}
for t in chebpts1(22):
    λ = t*data["λ_max"]
    model = glc.model(cell, spin=1)
    model.set_onsite(site, -0.1*Sz**2)
    model.add_exchange(glc.neighbours(cell), -λ/12)
    calc = glc.nlce(model, order=6, temperatures=temperatures)
    C = calc.run(threads=8).heat_capacity().values
    # Clusters of one spin give the specific heat at λ = 0.
    data["one spin"] = C[0]
    data["samples"].append([t, C[-1]])

with open("result.json", "w") as f:
    json.dump(data, f)
