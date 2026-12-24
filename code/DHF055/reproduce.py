"""Strong-coupling approach to the magnetization process of polymerized quantum spin chains"""
import json

import glc

data = {}
# At each plateau, compare the inferred edge using two different fields.
intervals = {
    "p2": (10, {"gap": [0, 0.125]}),
    "p3": (5, {"lower": [0.5, 0.375], "upper": [1, 1.125]}),
    "p4": (2, {"gap": [0, 0.125], "lower": [0.875, 1], "upper": [1.5, 1.375]}),
    "inv3": (11, {"lower": [0.25, 0.375], "upper": [0.75, 0.625]}),
    "inv4": (11, {"lower": [0.25, 0.375], "upper": [0.75, 0.625]}),
}


def chain(period, width, field, order, ratio=1):
    cell = glc.unit_cell([1])
    sites = [cell.add_site([0]) for _ in range(period)]
    model = glc.model(cell, spin=0.5, field=[0, 0, field])
    for left, right in zip(sites, sites[1:]):
        model.add_exchange(left, right, [0], 1)
    if ratio:
        model.add_exchange(sites[-1], sites[0], [1], ratio)
    # Direct expansion about a p-mer, inverse about a dimer and isolated spins.
    blocks = [sites[:width]] + [[s] for s in sites[width:]]
    calc = glc.local_product(model, blocks=blocks, order=order)
    calc.add_excitations()
    return calc.run(threads=4 if order > 1 else 1).to_dict()  # Parallelize the higher orders.


for name, (order, fields) in intervals.items():
    p = int(name[-1])
    width = 2 if name.startswith("inv") else p
    for edge, values in fields.items():
        for i, h in enumerate(values):
            data[f"{name}_{edge}_{i}"] = chain(p, width, h, order)
for p in (3, 4):
    data[f"mixed_{p}"] = chain(p, 2, 0.5, 11)
for p in (2, 3, 4):
    for i, ratio in enumerate([0, 0.5, 1, 2]):
        data[f"sat_{p}_{i}"] = chain(p, 1, 4, 1, ratio)  # Polarized state.

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
