"""Oitmaa and Singh, Phys. Rev. B 84, 094424 (2011). J1-J2-J3 model on the honeycomb lattice.

    H = J1 Σ_<ij> S_i·S_j + J2 Σ_(ik) S_i·S_k + J3 Σ_[il] S_i·S_l,  spin 1/2, J1 = 1,
with first, second and third neighbours. Dimer expansion about the staggered dimer state of Fig. 4:
singlets on all J1 bonds of one direction. λ multiplies every other exchange. Energy per spin to
order 8, for J3 = 0 (Fig. 8) and J3 = 0.3 (Fig. 9).
"""
import json
from math import sqrt
import glc

# One dimer (a, b) per cell, along the x axis.
cell = glc.unit_cell([3/2, sqrt(3)/2], [3/2, -sqrt(3)/2])
a = cell.add_site([0, 0])
b = cell.add_site([1, 0])

data = {}
for J3, J2_values in [(0, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]), (0.3, [0.6])]:
    data[f"J3={J3}"] = {}
    for J2 in J2_values:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), 1)
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
        if J3:
            model.add_exchange(glc.neighbours(cell, shell=3), J3)
        # With third neighbours, order 8 has more clusters than the default limit of 100,000.
        calc = glc.local_product(model, blocks=[[a, b]], order=8, symmetry=True,
                                 limits={"max_clusters": 2_000_000})
        data[f"J3={J3}"][J2] = calc.run(threads=8).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
