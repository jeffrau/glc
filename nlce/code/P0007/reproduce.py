"""Khatami, Helton and Rigol, Phys. Rev. B 85, 064401 (2012). A model of clinoatacamite.

Heisenberg model with S = 1/2, Eq. (1), H = Σ_<ij> J_ij S_i·S_j, on the anisotropic checkerboard
lattice of Fig. 3. The lattice is made of crossed squares that share corners. Three of every four
spins form a kagome lattice with J = 1 on all its bonds. The fourth spin is coupled by J' to the
three kagome spins of one square and by J" to those of the other:
    J' = J" = 1       the planar pyrochlore lattice,
    J' = J" = 0       the kagome lattice and free spins,
    J' = -0.1, J" = 0  the model of clinoatacamite.
Numerical linked cluster expansion in squares for the uniform susceptibility, the heat capacity
and the entropy. Order 0 is a single spin.
"""
import csv
import json
from itertools import combinations
import glc

# J', J" and the largest number of squares. The paper has six squares for every coupling.
runs = {"u1_5": (1, 1, 5), "u1_6": (1, 1, 6), "u075_5": (0.75, 0.75, 5), "u05_5": (0.5, 0.5, 5),
        "u025_5": (0.25, 0.25, 5), "u0_5": (0, 0, 5), "triangle0_6": (0, 0, 6),
        "uclino_5": (-0.1, 0, 5), "clino_reduced_6": (-0.1, 0, 6)}

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

cell = glc.unit_cell([2, 0], [0, 2])
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [1, 0], [0, 1], [1, 1])]  # c is the fourth spin
# The two crossed squares as (spin, cell), with coupling J' to c in the first and J" in the second.
squares = [[(a, [0, 0]), (b, [0, 0]), (c, [0, 0]), (d, [0, 0])],
           [(a, [1, 1]), (b, [0, 1]), (c, [1, 0]), (d, [0, 0])]]

data = {}
for name, (Jprime, Jpprime, order) in runs.items():
    T = sorted({float(row["x"]) for row in reference if row["model"] == name})
    model = glc.model(cell, spin=0.5)
    units = []
    for square, weak in zip(squares, (Jprime, Jpprime)):
        # Without a coupling to c the square is a triangle. That leaves every order the same and
        # the clusters are smaller.
        corners = [(spin, r) for spin, r in square if spin != c or weak != 0]
        units.append([spin.at(r) for spin, r in corners])
        for (s, r), (t, q) in combinations(corners, 2):
            model.add_exchange(s, t, [q[0] - r[0], q[1] - r[1]], weak if c in (s, t) else 1)

    # Double precision is enough here, and faster for clusters of up to 19 spins.
    calc = glc.nlce(model, expansion=glc.units(units), order=order, temperatures=T,
                    arithmetic="double")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    # Values per spin, summed through 0, 1, 2, ... squares.
    data[name] = {"T": T, "S": result.entropy().values, "Cv": result.heat_capacity().values,
                  "chi": result.susceptibility("Sz").values}

with open("result.json", "w") as f:
    json.dump(data, f)
