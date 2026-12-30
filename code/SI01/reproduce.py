"""Wentworth and Wang, Phys. Rev. B 36, 8687 (1987). Spin-1 ferromagnet on the fcc lattice.

    H = -J Σ_ij [Sᶻ_i Sᶻ_j + R (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] - D Σ_i (Sᶻ_i)² - h Σ_i Sᶻ_i,  Eq. (1).
The sum counts each bond twice, so a bond carries -2J. Two kinds of series in βJ:

1. The susceptibility at D = h = 0, Eq. (44). An ordinary high-temperature series.
2. Susceptibility, magnetization and specific heat with the single-spin problem treated
   exactly, Eqs. (A1)-(A3). These have fixed x = βD and y = β(h + 24JM), where M = <Sᶻ> and
   24J is twice J times the 12 neighbours. GLC gives the full answer at chosen values of
   u = βJ on clusters of a few spins, and compare.py takes the powers of u from a fit.
   A connected cluster of s spins has at least s - 1 bonds, so uⁿ needs n + 1 spins.
"""
import json
from math import cosh, exp, sinh
import numpy as np
from numpy.polynomial.chebyshev import chebpts1
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
site = cell.add_site([0, 0, 0])
_, _, Sz = glc.spin_components()
data = {}

# 1. The coefficient of (βJ)ⁿ is a polynomial in R of degree n ≤ 6, so seven values fix it.
data["D = 0"] = []
for R in (0, 0.5, -0.5, 1, -1, 2, -2):
    model = glc.model(cell, spin=1)
    model.add_exchange(glc.neighbours(cell), [[-2*R, 0, 0], [0, -2*R, 0], [0, 0, -2]])
    # The order counts two powers of β that belong to the field. There are over 100,000 clusters.
    # max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=8, symmetry=True, limits={"max_clusters": 300_000})
    calc.add_observable("M", glc.spin("z"))
    data["D = 0"].append([R, calc.run(threads=8).susceptibility("M").coefficients[1:]])

# 2. The full answer at β = 1.
def clusters(x, field, R, u, spins, **options):
    model = glc.model(cell, spin=1)
    model.set_onsite(site, -x*Sz**2 - field*Sz)
    model.add_exchange(glc.neighbours(cell), [[-2*R*u, 0, 0], [0, -2*R*u, 0], [0, 0, -2*u]])
    return glc.nlce(model, order=spins, betas=[1], **options)

# Susceptibility at x = 1.5, y = 0, R = 0.75, for |24u| < 0.32. Seven spins matter only for u⁶.
# Their contribution starts at that power, so it can be fitted over a wider range, |24u| < 0.78.
x, R = 1.5, 0.75
data["six spins"] = {"u_max": 0.32/24, "samples": []}
for t in chebpts1(19):
    u = t*0.32/24
    calc = clusters(x, 0, R, u, spins=6)
    calc.add_observable("M", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("M")
    # Sums over clusters of up to 1, 2, ..., 6 spins.
    data["six spins"]["samples"].append([t, [v for v, in chi.values]])

data["seven spins"] = {"u_max": 0.78/24, "samples": []}
for t in chebpts1(18):
    u = t*0.78/24
    calc = clusters(x, 0, R, u, spins=7, arithmetic="double", limits={"max_clusters": 1_000_000})
    calc.add_observable("M", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("M")
    data["seven spins"]["samples"].append([t, chi.increments[-1][0]])

# Magnetization through u³ and specific heat through u², from clusters of up to four spins.
data["field"] = []
for x, y, R in [(1.5, 0, 0.75), (1.5, 1, 0.75), (0.8, 0, 0.25), (0.8, 0.6, 0.25)]:
    # At fixed y the external field is y - 24uM. Take M = p here, its value at u = 0.
    # compare.py corrects for the difference.
    p = 2*sinh(y) / (exp(-x) + 2*cosh(y))
    samples = []
    for t in chebpts1(19):
        u = t*0.54/24
        calc = clusters(x, y - 24*u*p, R, u, spins=4)
        if y:
            calc.add_expectation("M", glc.spin("z"))
            values = calc.run().expectation("M").values
        else:
            values = calc.run().heat_capacity().values
        samples.append([t, values[-1][0]])
    data["field"].append({"x": x, "y": y, "R": R, "u_max": 0.54/24, "samples": samples})

with open("result.json", "w") as f:
    json.dump(data, f)
