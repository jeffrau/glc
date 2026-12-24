"""Eq. (34), critical square Ising model. Appendix C orders rectangles by maximum side."""
import json

import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[2*3.044, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
calc = glc.nlce(model, ground_state=True, order=4,
                expansion=glc.rectangles(ordering="extent"))
cuts = [([1, 0], 0.5), ([0, 1], 0.5)]
indices = [i/20 for i in range(16, 81)]
r = glc.renyi_entropy(calc, planes=cuts, indices=indices, threads=2)
data = [[a, r.entropy(a).at_order(3)[0], r.entropy(a).at_order(4)[0]]
        for a in indices]

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
