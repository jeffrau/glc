"""Hayre et al., Phys. Rev. B 87, 184423 (2013). Yb2Ti2O7 in a magnetic field.

Pseudospin 1/2 on the pyrochlore lattice, with exchange written in local axes, Eq. (1),
    H = Σ_<ij> { Jzz Sᶻ_i Sᶻ_j - J± (S⁺_i S⁻_j + S⁻_i S⁺_j) + J±± (γ_ij S⁺_i S⁺_j + h.c.)
                 + Jz± [Sᶻ_i (ζ_ij S⁺_j + ζ*_ij S⁻_j) + (i ↔ j)] } - μ_B Σ_i h·g_i·S_i,
where ζ = -γ*. Numerical linked cluster expansion in tetrahedra for the magnetization,
heat capacity and entropy. Order 0 is a single spin.
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

Jzz, Jpm, Jpp, Jzpm = 0.17, 0.05, 0.05, -0.14  # meV
gxy, gzz = 4.32, 1.80
k_B = 0.08617333262   # meV/K
mu_B = 0.05788381806  # meV/T

# Local axes of the four spins, in cubic coordinates.
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
x = np.array([[-2, 1, 1], [-2, -1, -1], [2, 1, -1], [2, -1, 1]]) / np.sqrt(6)
y = np.cross(z, x)

# γ_ij between the four spins of a tetrahedron.
w = np.exp(2j*np.pi/3)
gamma = [[0, 1, w, w*w], [1, 0, w*w, w], [w, w*w, 0, 1], [w*w, w, 1, 0]]

def exchange(gamma):
    """Matrix J with S_i·J·S_j equal to the exchange in Eq. (1), divided by k_B."""
    c, s = gamma.real, gamma.imag
    return np.array([
        [2*(-Jpm + Jpp*c), -2*Jpp*s, -2*Jzpm*c],
        [-2*Jpp*s, 2*(-Jpm - Jpp*c), -2*Jzpm*s],
        [-2*Jzpm*c, -2*Jzpm*s, Jzz]]) / k_B

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
spins = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
# Each tetrahedron as (spin, cell). One lies inside a cell and one joins four cells.
tetrahedra = [[(0, [0, 0, 0]), (1, [0, 0, 0]), (2, [0, 0, 0]), (3, [0, 0, 0])],
              [(0, [0, 0, 0]), (1, [-1, 0, 0]), (2, [0, -1, 0]), (3, [0, 0, -1])]]
units = [[spins[i].at(shift) for i, shift in t] for t in tetrahedra]

# Evaluate at the temperatures (K) read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

directions = {"d100": [1, 0, 0], "d110": [1, 1, 0], "d111": [1, 1, 1]}
fields = {"h02": 0.2, "h05": 0.5, "h1": 1, "h3": 3, "h5": 5}  # tesla

data = {}
for name in dict.fromkeys(row["model"] for row in reference):  # for example d100_h02_n3_base
    direction, h, order, _ = name.split("_")
    order = int(order[1:])
    n = np.array(directions[direction]) / np.linalg.norm(directions[direction])
    temperatures = sorted({float(row["x"]) for row in reference if row["model"] == name})

    model = glc.model(cell, spin=0.5, field=(fields[h]*n).tolist(), mu_b=mu_B/k_B)
    for i, spin in enumerate(spins):
        # The columns are the moments of Sˣ, Sʸ and Sᶻ along the cubic axes.
        model.set_g(spin, np.column_stack([gxy*x[i], gxy*y[i], gzz*z[i]]).tolist())
    for t in tetrahedra:
        for (i, a), (j, b) in combinations(t, 2):
            bond = cell.bond(spins[i], spins[j], np.subtract(b, a).tolist())
            model.add_exchange(bond, exchange(gamma[i][j]+0j).tolist())

    calc = glc.nlce(model, expansion=glc.units(units), order=order, temperatures=temperatures,
                    arithmetic="double", solver="ed")
    if order == 3:  # The paper's fourth order is compared for the heat capacity and entropy.
        calc.add_expectation("M", glc.moment((n/(mu_B/k_B)).tolist()))  # in units of μ_B
    result = calc.run(threads=8)
    quantities = {"C_over_R": result.heat_capacity(), "S_over_R": result.entropy()}
    if order == 3:
        quantities["M"] = result.expectation("M")
    # Values per spin, summed through each order.
    data[name] = {"T": temperatures}
    for quantity, values in quantities.items():
        data[name][quantity] = [[v.real for v in values.at_order(k)] for k in range(order + 1)]

with open("result.json", "w") as f:
    json.dump(data, f)
