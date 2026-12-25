"""Beare et al., Phys. Rev. B 108, 174411 (2023), Fig. 6. Ce2Zr2O7 in a magnetic field h.

Pseudospin 1/2 on the pyrochlore lattice, Eq. (2) with θ = 0,
    H = Σ_<ij> [Jx Sˣ_i Sˣ_j + Jy Sʸ_i Sʸ_j + Jz Sᶻ_i Sᶻ_j] - g_z μ_B Σ_i (h·z_i) Sᶻ_i,
where z_i is the local axis at site i. Numerical linked cluster expansion in tetrahedra for
the magnetization along h, through fourth order. Order 0 is a single spin.
"""
import csv
import json
import numpy as np
import glc

Jx, Jy, Jz = 0.063, 0.062, 0.011  # meV
g_z = 2.38
k_B = 0.08617333262145  # meV/K
mu_B = 0.05788381806    # meV/T

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])  # times 1/√3
bonds = glc.neighbours(cell)

# Evaluate at the temperatures (K) read from the figure.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for h, field_name in [(0.1, "f6_01"), (1, "f6_1")]:  # tesla
    for direction, vector in [("111", [1, 1, 1]), ("110", [1, -1, 0])]:
        name = f"{field_name}_{direction}"
        T = sorted({float(row["x"]) for row in reference if row["model"] == name})

        g = g_z * (z @ vector)/(np.sqrt(3)*np.linalg.norm(vector))  # moment of Sᶻ_i along h, in μ_B
        model = glc.model(cell, spin=0.5)
        model.add_exchange(bonds, [[Jx, 0, 0], [0, Jy, 0], [0, 0, Jz]])
        for spin, g_i in zip(cell.sites, g):
            model.set_field(spin, [0, 0, g_i*mu_B*h])

        calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=4,
                        temperatures=[k_B*t for t in T])
        calc.add_expectation("M", glc.spin("z", weights=g.tolist()))
        M = calc.run(threads=8).expectation("M")
        # In μ_B per Ce, summed through each order.
        data[name] = {"h": h, "T": T,
                      "M": [[v.real for v in M.at_order(n)] for n in range(5)]}

with open("result.json", "w") as f:
    json.dump(data, f)
