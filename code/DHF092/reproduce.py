"""Orthogonal dimers with unit intradimer exchange and equal interdimer bonds x.

A uniform field selects one spin projection of the triplet. Conservation of total Sᶻ
means that the field shifts the energy of this branch by exactly −1/4.
"""
import json
import glc

cell = glc.unit_cell([1, 1, 0], [-1, 1, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
a, b, c, d = [cell.add_site(p) for p in [[0, -.5], [0, .5], [.5, 0], [1.5, 0]]]
model = glc.model(cell, spin=.5, field=[0, 0, .25])
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)

calc = glc.local_product(model, blocks=[[a, b], [c, d]], block_origins=[[0, 0], [1, 0]],
                         order=15, algorithm="abstract_graphs",
                         limits=dict(max_clusters=1_000_000, max_local_workspace_bytes=2**31,
                                     occupation_bound=True))
calc.add_excitations()
with open("result.json", "w") as f:
    json.dump(calc.run(threads=4).to_dict(), f)
