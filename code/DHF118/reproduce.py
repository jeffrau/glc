"""Brenig, Eq. (1). Six independent weak exchanges in a tetrahedral magnet."""
from itertools import combinations
import json
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
a, b, c, d = ring = [cell.add_site([x, y, 0]) for x, y in [(0, 0), (0, .5), (.5, .5), (.5, 0)]]
x, y, z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
links = [
    [(a, c, [0, 0, 0]), (b, d, [0, 0, 0])],
    [(d, a, x), (c, b, x), (b, a, y), (c, d, y)],
    [(c, a, [1, 1, 0]), (b, d, [-1, 1, 0])],
    [(c, a, x), (b, d, y)],
    [(i, j, z) for i in (b, d) for j in (a, c)],
    [(i, i, z) for i in ring],
]

edges = [cell.bond(u, ring[(i+1)%4], [0, 0, 0]) for i, u in enumerate(ring)]
weak = [[cell.bond(u, v, step) for u, v, step in group] for group in links]

# Single couplings fix squares. Each pair then isolates one mixed term.
samples = [[int(i in active) for i in range(6)]
           for size in (1, 2) for active in combinations(range(6), size)]
out = []
for js in samples + [[.5, 1, -.5, .25, -.25, .75]]:
    model = glc.model(cell, spin=0.5)
    strong = model.add_exchange(edges, 1)
    for strength, bonds in zip(js, weak):
        model.add_exchange(bonds, strength)
    calc = glc.local_product(model, blocks=[ring], strong=strong, order=2)
    calc.add_excitations()
    r = calc.run(threads=1)
    out.append([js, r.to_dict()["hopping"]])

with open("result.json", "w") as f:
    json.dump(out, f, allow_nan=False)
