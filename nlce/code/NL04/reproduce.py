"""Applegate et al., Phys. Rev. Lett. 109, 097205 (2012). Yb2Ti2O7 in zero field.

Pseudospin 1/2 on the pyrochlore lattice, with exchange written in local axes, Eq. (1),
    H = Σ_<ij> { Jzz Sᶻ_i Sᶻ_j - λJ± (S⁺_i S⁻_j + S⁻_i S⁺_j) + λJ±± (γ_ij S⁺_i S⁺_j + h.c.)
                 + λJz± [Sᶻ_i (ζ_ij S⁺_j + ζ*_ij S⁻_j) + (i ↔ j)] },
where ζ = -γ*. Numerical linked cluster expansion in up to four tetrahedra for the heat
capacity and entropy. Order 0 is a single spin.
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

k_B = 0.08617333262145  # meV/K

exchange = {  # Jzz, J±, J±± and Jz± in meV, from Refs. 18, 17 and 21 of the paper
    "Ross": (0.166, 0.05, 0.05, -0.14),
    "Thompson": (0.023, 0.038, 0.007, -0.040),
    "Chang": (0.059, 0.023, 0.006, -0.029)}
scale = {"0": 0, "02": 0.2, "05": 0.5, "1": 1}  # λ

# γ_ij between the four spins of a tetrahedron.
w = np.exp(2j*np.pi/3)
gamma = np.array([[0, 1, w, w*w], [1, 0, w*w, w], [w, w*w, 0, 1], [w*w, w, 1, 0]])

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
spins = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
# Each tetrahedron as (spin, cell). One lies inside a cell and one joins four cells.
tetrahedra = [[(0, [0, 0, 0]), (1, [0, 0, 0]), (2, [0, 0, 0]), (3, [0, 0, 0])],
              [(0, [0, 0, 0]), (1, [-1, 0, 0]), (2, [0, -1, 0]), (3, [0, 0, -1])]]
units = [[spins[i].at(shift) for i, shift in t] for t in tetrahedra]

# Evaluate at the temperatures (K) read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
temperatures = {}
for row in reference:
    name = row["model"].rsplit("_", 1)[0]  # for example Ross_05 for λ = 0.5
    temperatures.setdefault(name, set()).add(float(row["x"]))

data = {}
for name, T in temperatures.items():
    source, lam = name.split("_")
    Jzz, Jpm, Jpp, Jzpm = exchange[source]
    Jpm, Jpp, Jzpm = [scale[lam]*J for J in (Jpm, Jpp, Jzpm)]

    model = glc.model(cell, spin=0.5)
    for t in tetrahedra:
        for (i, a), (j, b) in combinations(t, 2):
            c, s = gamma[i, j].real, gamma[i, j].imag
            J = np.array([  # S_i·J·S_j is the exchange in Eq. (1)
                [2*(-Jpm + Jpp*c), -2*Jpp*s, -2*Jzpm*c],
                [-2*Jpp*s, 2*(-Jpm - Jpp*c), -2*Jzpm*s],
                [-2*Jzpm*c, -2*Jzpm*s, Jzz]]) / k_B
            bond = cell.bond(spins[i], spins[j], np.subtract(b, a).tolist())
            model.add_exchange(bond, J.tolist())

    # Double precision is enough here, and faster for the 8192 states of 13 spins.
    calc = glc.nlce(model, expansion=glc.units(units), order=4, temperatures=sorted(T),
                    arithmetic="double")
    result = calc.run(threads=8)
    # Values per spin, summed through each order.
    data[name] = {"T": sorted(T), "Cv": result.heat_capacity().values,
                  "S": result.entropy().values}

with open("result.json", "w") as f:
    json.dump(data, f)
