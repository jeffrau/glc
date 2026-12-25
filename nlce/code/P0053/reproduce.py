"""Bhattaram and Khatami, Phys. Rev. E 100, 013305 (2019), Figs. 4 and 5.

Heisenberg antiferromagnet on the checkerboard lattice, S = 1/2, Eq. (1),
    H = Σ_<ij> J_ij S_i·S_j,
with J = 0.5 between nearest neighbours and J' = 1 on both diagonals of every second square.
Numerical linked cluster expansion in these crossed squares. Order n has n squares and
order 0 is a single spin.
"""
import csv
import json
import glc

J, J_diagonal = 0.5, 1

cell = glc.unit_cell([1, 1], [-1, 1])
a, b = cell.add_site([0, 0]), cell.add_site([0, 1])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), J)
model.add_exchange(a, a, [1, 0], J_diagonal)
model.add_exchange(b, b, [0, 1], J_diagonal)
# The corners (0, 0), (1, 0), (1, 1) and (0, 1). Every bond belongs to one such square.
squares = glc.units([[a, b.at([0, -1]), a.at([1, 0]), b]])

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f)})

# Double precision is enough for these figures, and faster for the 16 spins at order 5.
calc = glc.nlce(model, expansion=squares, order=5, temperatures=T, arithmetic="double")
result = calc.run(threads=8)

# Values per spin, summed through three, four and five squares.
data = {"T": T}
for name, values in [("energy", result.energy), ("heat", result.heat_capacity()),
                     ("entropy", result.entropy())]:
    data[name] = [values.at_order(n) for n in (3, 4, 5)]

with open("result.json", "w") as f:
    json.dump(data, f)
