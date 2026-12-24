"""Unfrustrated honeycomb bilayer. The expansion variable is J1/J⊥."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0, 0], [.5, sqrt(3)/2, 0], [0, 0, 3], dimension=2,
                     coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])
c, d = cell.add_site([1/3, 1/3]), cell.add_site([1/3, 1/3])
data = {}
for spin, order in [(0.5, 10), (1.5, 6)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    for shift in [[0, 0], [-1, 0], [0, -1]]:
        model.add_exchange(a, c, shift, 1)
        model.add_exchange(b, d, shift, 1)

    # Sparse waves reduce storage for the two triplet branches.
    calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=order,
                             symmetry=True, wave_storage="sparse")
    calc.add_excitations()
    data[spin] = calc.run(threads=6).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
