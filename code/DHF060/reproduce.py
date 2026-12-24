"""Checkerboard antiferromagnet, Eqs. (1), (6) and (7). The strong square has J = 1."""
import json

import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site(p) for p in ([0, 0], [0, .5], [.5, .5], [.5, 0])]
model = glc.model(cell, spin=0.5)
for u, v in [(a, b), (b, c), (c, d), (d, a)]:
    model.add_exchange(u, v, [0, 0], 1)

# Each weak link in Eq. (1) couples the total spins of two facing edges.
for side, other, shift in [([c, d], [a, b], [1, 0]), ([b, c], [a, d], [0, 1])]:
    for u in side:
        for v in other:
            model.add_exchange(u, v, shift, 1)

# The four-spin singlet is the vacuum. Keep all three lowest triplet states.
calc = glc.local_product(model, blocks=[[a, b, c, d]], order=7, symmetry=True)
calc.add_excitations()
result = calc.run(threads=8)
with open("result.json", "w") as f:
    json.dump(result.to_dict(), f, allow_nan=False)
