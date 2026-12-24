"""Heisenberg–Γ honeycomb dimers for Fig. 7. Here λ = t/(1−2t)."""
import json
import math
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])
data = {}
for angle in [.078, .465, .629, 1.070, 1.313, 1.750]:
    theta = math.pi*angle
    J, gamma = -math.cos(theta), math.sin(theta)
    model = glc.model(cell, spin=0.5)
    # Z is the strong bond. X and Y have the common expansion factor λ.
    for axis, shift in enumerate([[1, 0], [0, 1], [0, 0]]):
        exchange = [[0]*3 for _ in range(3)]
        for i in range(3):
            exchange[i][i] = J
        i, j = (axis+1) % 3, (axis+2) % 3
        exchange[i][j] = exchange[j][i] = gamma
        model.add_exchange(a, b, shift, exchange)
    calc = glc.local_product(model, blocks=[[a, b]], order=7, symmetry=True)
    data[angle] = calc.run(threads=3).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
