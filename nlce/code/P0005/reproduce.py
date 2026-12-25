"""Khatami and Rigol, Phys. Rev. B 83, 134431 (2011). The checkerboard lattice.

Heisenberg antiferromagnet with S = 1/2 on the square lattice, where every second square
has bonds along both diagonals, Eq. (1),
    H = J Σ_<ij> S_i·S_j + J' Σ_<<ij>> S_i·S_j,
with J on the sides of the squares and J' on the diagonals. Numerical linked cluster expansion in
crossed squares for the energy, entropy, heat capacity and uniform susceptibility. Order 0 is
a single spin.
"""
import csv
import json
import glc

# J, J' and the largest number of squares for the panels of Fig. 5. The seventh is also Fig. 4,
# and the last is also the curve for J = J' in Fig. 6. The paper has six squares throughout.
runs = {"uniform_0_n5": (1, 0, 5), "uniform_1_n5": (1, 0.25, 5), "uniform_2_n5": (1, 0.5, 5),
        "uniform_3_n5": (1, 0.75, 5), "uniform_4_n5": (1, 1, 5), "uniform_5_n5": (0.75, 1, 5),
        "uniform_6_n5": (0.5, 1, 5), "uniform_7_n5": (0.25, 1, 5), "same_grid_4_n6": (1, 1, 6)}

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

cell = glc.unit_cell([1, 1], [-1, 1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
crossed_square = [a, b, a.at([1, 0]), b.at([0, 1])]

data = {}
for name, (J, Jprime, order) in runs.items():
    T = sorted({float(row["x"]) for row in reference if row["model"] == name})
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), J)
    model.add_exchange(a, a, [1, 0], Jprime)
    model.add_exchange(b, b, [0, 1], Jprime)

    # Double precision is enough here, and faster for clusters of up to 19 spins.
    calc = glc.nlce(model, expansion=glc.units([crossed_square]), order=order, temperatures=T,
                    arithmetic="double")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    # Values per spin, summed through 0, 1, 2, ... squares.
    data[name] = {"T": T, "E": result.energy.values, "S": result.entropy().values,
                  "Cv": result.heat_capacity().values, "chi": result.susceptibility("Sz").values}

with open("result.json", "w") as f:
    json.dump(data, f)
