"""Oitmaa, Table II. Néel expansion with J = 1 - alpha and K = -alpha."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1,0,0], [.5,sqrt(3)/2,0], [0,0,3], dimension=2,
                     coordinates="fractional")
a, b = cell.add_site([0,0]), cell.add_site([1/3,1/3])
data = {}
# The unshifted 0.38 reference becomes unstable at ten flipped spins.
for alpha, order in [(.30, 14), (.35, 14), (.38, 8)]:
    model = glc.model(cell, spin=0.5)
    J, K = 1-alpha, -alpha
    for axis, shift in enumerate(([-1,0], [0,-1], [0,0])):
        # J on all components, with an extra 2K on the corresponding x, y or z bond.
        exchange = [[J*(i==j) + 2*K*(i==j==axis) for j in range(3)] for i in range(3)]
        model.add_exchange(a, b, shift, exchange)
    # Order 14 requires more than 100,000 symmetry orbits on the honeycomb lattice.
    calc = glc.ising(model, axes=[[0,0,1],[0,0,-1]], order=order, algorithm="sites",
                     symmetry=True, limits=dict(max_clusters=1_500_000))
    data[alpha] = calc.run(threads=10).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
