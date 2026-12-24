"""Zheng et al., Tables I–II. Triangular antiferromagnet in the local 120° frames."""
import json
from math import sqrt

import glc

cell = glc.unit_cell([1, 0], [-0.5, sqrt(3)/2])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
# Orient all three bonds along a +120° turn of the ordered moment.
s = sqrt(3)/2
for step in ([1, 0], [0, 1], [-1, -1]):
    model.add_exchange(a, a, step, [[-0.5, 0, -s], [0, 1, 0], [s, 0, -0.5]])

data = {}
for t in (0, 1):
    # The local field cancels at λ=1. Order eleven needs 2,177,463 translated clusters.
    calc = glc.ising(model, order=11, axes=[[0, 0, 1]], auxiliary_field=t,
                     algorithm="sites", symmetry=True, limits=dict(max_clusters=3_000_000))
    calc.add_observable("spin", glc.spin("z"))  # Sublattice moment along local z.
    r = calc.run(threads=8)
    data[f"triangular_t{t}"] = dict(energy=r.energy.coefficients,
                                   observable=r.expectation("spin").coefficients)

# Eq. (9) gives the one-magnon hopping series at t=1.
# Order nine needs 461,430 translated clusters, above the default 100,000.
calc = glc.ising(model, order=9, axes=[[0, 0, 1]], auxiliary_field=1,
                 algorithm="sites", symmetry=True, limits=dict(max_clusters=500_000))
calc.add_excitations()
result = calc.run(threads=6)

data["magnon"] = result.to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
