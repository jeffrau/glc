"""Square-lattice transverse-field Ising model, second Rényi entropy in nats.
Tables I–IV use J/h at high field and h/J at low field.
"""
import json

import glc
from glc.experimental import renyi_entropy

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

# Six workers share the connected-cluster sums. Both cuts pass halfway between lattice sites.
x, y = ([1, 0], 0.5), ([0, 1], 0.5)
low = glc.ising(model, axes=[[0, 0, 1]], order=16)
high = glc.high_field(model, order=10)
# The longer high-field line series needs a larger cluster allowance.
line = glc.high_field(model, order=12, limits=dict(max_clusters=1_000_000))
data = {}
for name, calc, planes in [("high_line", line, [x]), ("high_corner", high, [x, y]),
                           ("low_line", low, [x]), ("low_corner", low, [x, y])]:
    entropy = renyi_entropy(calc, planes=planes, indices=[2], threads=6)
    data[name] = entropy.series(2).coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
