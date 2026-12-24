"""Triangular and kagome transverse-field Ising gaps in units of 2h.
The expansion variable is J/(2h), with the field along the local z axis.
"""
import json
from math import sqrt

import glc

# Start at the two gap momenta, then sample the full zone in reciprocal units.
q = [[1/3, -1/3], [-1/3, 1/3]] + [[i/6, j/6] for i in range(6) for j in range(6)]
data = {}
for name, order in [("triangular", 10), ("kagome", 12)]:
    cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2],
                         dimension=2, coordinates="fractional")
    cell.add_site([0, 0, 0])
    if name == "kagome":  # Kagome basis on the triangular Bravais lattice.
        cell.add_site([0.5, 0, 0])
        cell.add_site([0, 0.5, 0])
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    model.add_exchange(glc.neighbours(cell), [[4, 0, 0], [0, 0, 0], [0, 0, 0]])
    # Use lattice symmetries and allow the large high-order cluster lists.
    calc = glc.high_field(model, order=order, symmetry=True, limits=dict(max_clusters=4_000_000))
    calc.add_excitations()
    result = calc.run(threads=8)  # Distribute the two large cluster lists.
    data[name] = dict(points=result.band_branches(q), clusters=result["cluster_count"],
                      states=result["largest_cluster_states"])

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
