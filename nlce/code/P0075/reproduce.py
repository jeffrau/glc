"""Yahne et al., Phys. Rev. X 14, 011005 (2024), Figs. 6(a) and 7(a). Ce2Sn2O7.

Pseudospin 1/2 on the pyrochlore lattice, Eq. (1),
    H = Σ_<ij> [Jx Sˣ_i Sˣ_j + Jy Sʸ_i Sʸ_j + Jz Sᶻ_i Sᶻ_j]
        - g_z μ_B Σ_i (h·z_i) (Sᶻ_i cos θ + Sˣ_i sin θ),
where z_i is the local axis at site i and h is along [111]. Numerical linked cluster expansion
in tetrahedra. One isolated spin is order 0. Temperatures are in K.
"""
from itertools import combinations
import json
from math import cos, pi, sin
import numpy as np
import glc

Ja, Jb, Jc = 0.0452, -0.0014, -0.0122  # meV, best NLCE fit in the legend of Fig. 12
# The three assignments of Eq. (D5). The angles θ are the minima of the goodness of fit in
# Fig. 7(b). For abc, Eq. (2) prints 0.19π, but the curve in Fig. 7(a) does not fit that angle.
curves = {"f7a_abc": (Ja, Jb, Jc, 0.175*pi),
          "f7a_bac": (Jb, Ja, Jc, 0.5*pi),
          "f7a_bca": (Jb, Jc, Ja, 0.39*pi)}
g_z = 2.57
h = 0.01                # tesla
k_B = 0.08617333262145  # meV/K
mu_B = 0.05788381806    # meV/T

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])  # times 1/√3
g = g_z * (z @ [1, 1, 1])/3  # moment along h, in μ_B
bonds = glc.neighbours(cell)

with open("temperatures.json") as f:
    temperatures = json.load(f)

# Fig. 6(a). Zero field, seven tetrahedra (up to 22 spins) and C/R per Ce.
sites = list(cell.sites)
units = []
model = glc.model(cell, spin=0.5)
for shifts in ([[0, 0, 0]]*4, [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]):
    units.append([s.at(d) for s, d in zip(sites, shifts)])
    for i, j in combinations(range(4), 2):
        delta = np.subtract(shifts[j], shifts[i]).tolist()
        model.add_exchange(cell.bond(sites[i], sites[j], delta), np.diag([Ja, Jb, Jc]).tolist())
T = temperatures["heat"]
limits = dict(nlce_plan_sectors=True, nlce_sector_streaming=True,
              max_local_workspace_bytes=420 << 30, max_device_workspace_bytes=20 << 30,
              max_support_workspace_bytes=2 << 30)
calc = glc.nlce(model, expansion=glc.units(units), order=7, arithmetic="double",
                temperatures=[k_B*t for t in T], dense_solver="auto", limits=limits)
heat = calc.run(threads=5).heat_capacity()
data = {"heat": {"T": T, "increments": [[x.real for x in row] for row in heat.increments]}}

# Fig. 7(a). Magnetization along [111] at 0.01 T through four tetrahedra.
for name, (Jx, Jy, Jz, theta) in curves.items():
    T = temperatures[name]
    axis = np.round([sin(theta), 0, cos(theta)], 15)  # exactly [1, 0, 0] at θ = π/2

    model = glc.model(cell, spin=0.5)
    model.add_exchange(bonds, [[Jx, 0, 0], [0, Jy, 0], [0, 0, Jz]])
    for spin, g_i in zip(cell.sites, g):
        model.set_field(spin, (g_i*mu_B*h*axis).tolist())

    calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=4,
                    temperatures=[k_B*t for t in T])
    calc.add_expectation("M", glc.spin(axis.tolist(), weights=g.tolist()))
    M = calc.run(threads=8).expectation("M")
    # In μ_B per Ce, summed through each order.
    data[name] = {"T": T, "M": [[v.real for v in M.at_order(n)] for n in range(5)]}

with open("result.json", "w") as f:
    json.dump(data, f)
