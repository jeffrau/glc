"""Dimer order with striped correlations in the J1-J2 Heisenberg model"""
import json

import glc

data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site(x) for x in [[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]]]
model = glc.model(cell, spin=0.5)
# J1 on the square edges and J2 on the diagonals. The cell is one plaquette.
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange(glc.neighbours(cell, shell=2), 0.5)
limits = dict(max_clusters=5_000_000, worker_batch_size=128)
for name, order in [("energy", 7), ("bands", 3), ("dimerization", 2)]:
    calc = glc.local_product(model, order=order, blocks=[[a, b, c, d]],
                             block_origins=[[0, 0]], symmetry=True, limits=limits)
    if name == "bands":
        calc.add_excitations()
    if name == "dimerization":
        # Horizontal and vertical exchange derivatives have opposite signs.
        sites = [a, b, c, d]
        links = [(0, 1, [0, 0], 1), (3, 2, [0, 0], 1), (0, 3, [0, 0], -1), (1, 2, [0, 0], -1),
         (1, 0, [1, 0], 1), (2, 3, [1, 0], 1), (3, 0, [0, 1], -1), (2, 1, [0, 1], -1)]
        calc.add_static_response(glc.components([glc.product(cell.bond(sites[i], sites[j], shift), axis, axis, w)
                                for i, j, shift, w in links for axis in ("sx", "sy", "sz")]))
    data["i052_" + name] = calc.run(threads=8).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
