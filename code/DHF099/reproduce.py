"""Coupled dimers. Hopping series through total degree three."""
import json
from itertools import product
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])

def triplet(lam, u, v, order):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(b, a, [1, 0], lam)
    for i, j in product([a, b], repeat=2):
        exchange = (v + u)/2 if i == j else (v - u)/2
        if exchange:
            model.add_exchange(i, j, [0, 1], exchange)
    calc = glc.local_product(model, order=order, blocks=[[a, b]])
    calc.add_excitations()
    return calc.run().to_dict()

grid = [-1, -0.5, 0.5, 1]
data = {f"{i}{j}": triplet(1, u, v, 3)
        for i, u in enumerate(grid) for j, v in enumerate(grid)}
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
