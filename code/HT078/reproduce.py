"""Schmidt, Hauser, Lohmann and Richter, Phys. Rev. E 95, 042110 (2017), Figs. 5 and 6(a).

Heisenberg antiferromagnet on the cuboctahedron, twelve spins with four neighbours each,
    H = Σ_<ij> S_i·S_j,  each bond counted once.
The paper does not write H out. Its ground-state energy for the spin-1 chain, -1.4015 per spin,
fixes this normalization. High-temperature series for the heat capacity per spin, through β¹¹,
for spin 1/2 and 1.
"""
import json
from itertools import product
import glc

# The spins sit at the twelve points (±1, ±1, 0), (±1, 0, ±1) and (0, ±1, ±1). In a cell of side
# six the nearest neighbours all belong to the same cuboctahedron, so each cell is one molecule.
cell = glc.unit_cell([6, 0, 0], [0, 6, 0], [0, 0, 6])
for point in product([-1, 0, 1], repeat=3):
    if point.count(0) == 1:
        cell.add_site(point)

data = {}
# Rational arithmetic is available for spin 1/2 only.
for name, S, arithmetic in [("cuboctahedron S=1/2", 0.5, "rational"),
                            ("cuboctahedron S=1", 1, None)]:
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.high_temperature(model, order=11, symmetry=True, arithmetic=arithmetic)
    data[name] = [float(c) for c in calc.run(threads=8).heat_capacity().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
