"""Wentworth, Wang and Westwanski, J. Phys. C 20, 6255 (1987). Spin-1 ferromagnets.

    H = -J Σ_ij S_i·S_j - D Σ_i (Sᶻ_i)² - h Σ_i Sᶻ_i,  Eq. (3), on the fcc, bcc and sc lattices.
The sum counts each bond twice, so a bond carries -2J. The paper expands in u = βJ with the
single-spin problem treated exactly: x = βD and y = β(h + 2zJM) stay fixed, where M = <Sᶻ>
and z is the number of neighbours. Tables 1-3 give M and Table 4 gives χ/β at y = 0.

GLC gives the full M or χ/β at chosen values of u on clusters of up to five spins, and
compare.py takes the powers of u from a fit. Four bonds connect at most five spins, so these
clusters give every term through u⁴.
"""
import json
from math import cosh, exp, sinh
import numpy as np
from numpy.polynomial.chebyshev import chebpts1
import glc

_, _, Sz = glc.spin_components()
lattices = {
    "fcc": (12, glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])),
    "bcc": (8, glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1])),
    "sc": (6, glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])),
}

data = []
for name, (z, cell) in lattices.items():
    site = cell.add_site([0, 0, 0])
    for x, y in [(0.5, 0), (1.5, 0), (0.5, 0.75), (1.5, 1.25)]:
        # At fixed y the external field is y - 2zuM. Take M = p here, its value at u = 0.
        # compare.py corrects for the difference.
        p = 2*sinh(y) / (exp(-x) + 2*cosh(y))
        u_max = 0.5/(2*z)
        samples = []
        for t in chebpts1(21):
            u = t*u_max
            model = glc.model(cell, spin=1)  # β = 1
            model.set_onsite(site, -x*Sz**2 - (y - 2*z*u*p)*Sz)
            model.add_exchange(glc.neighbours(cell), -2*u)
            calc = glc.nlce(model, order=5, betas=[1])
            if y:
                calc.add_expectation("M", glc.spin("z"))
                values = calc.run(threads=8).expectation("M").values
            else:
                calc.add_observable("M", glc.spin("z"))
                values = calc.run(threads=8).susceptibility("M").values
            samples.append([t, values[-1][0]])
        data.append({"lattice": name, "z": z, "x": x, "y": y, "u_max": u_max, "samples": samples})

with open("result.json", "w") as f:
    json.dump(data, f)
