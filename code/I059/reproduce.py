"""Quantum Phase Transitions in the S=1 Shastry-Sutherland Model"""
import json

import glc

sx, sy, sz = glc.spin_components()
# Vary the exchanges on the orthogonal dimers to test the third-order energy.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
for name, j in [('orthogonal_1_1', 0.25), ('orthogonal_1_2', 0.5), ('orthogonal_1_3', 0.75)]:
    model = glc.model(cell, spin=1)
    for site in (a, b, c, d):
        model.set_onsite(site, -1.2 * sz**2)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(b, c, [0, 0], 1)
    model.add_exchange(c, a, [1, 0], 1)
    model.add_exchange(b, d, [0, 0], 1)
    model.add_exchange(d, a, [1, 0], 1)
    model.add_exchange(c, a, [0, 1], j)
    model.add_exchange(d, a, [1, -1], j)
    model.add_exchange(c, b, [0, 1], j)
    model.add_exchange(d, b, [1, -1], j)
    axes = [[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, -1]]  # Local quantization axes in site order.
    calc = glc.ising(model, order=3, axes=axes, algorithm='sites')
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
sites = [cell.add_site([0, 0]) for _ in range(8)]
for name, j in [('orthogonal_2_1', 0.25), ('orthogonal_2_2', 0.5), ('orthogonal_2_3', 0.75)]:
    model = glc.model(cell, spin=1)
    for site in sites:
        model.set_onsite(site, -1.2 * sz**2)
    for i, k, *shift in [(0, 1, 0, 0), (2, 3, 0, 0), (1, 2, 0, 0), (2, 4, 0, 0), (1, 3, 0, 0), (3, 4, 0, 0),
     (4, 5, 0, 0), (6, 7, 0, 0), (5, 6, 0, 0), (6, 0, 1, 0), (5, 7, 0, 0), (7, 0, 1, 0)]:
        model.add_exchange(sites[i], sites[k], shift, 1)
    for i, k, *shift in [(2, 0, 0, 1), (3, 4, 0, -1), (2, 1, 0, 1), (3, 5, 0, -1), (6, 4, 0, 1), (7, 0, 1, -1),
     (6, 5, 0, 1), (7, 1, 1, -1)]:
        model.add_exchange(sites[i], sites[k], shift, j)
    axes = [[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, -1], [0, 0, -1]]  # Local quantization axes in site order.
    # Compare the phase-specific series even where this phase is metastable.
    calc = glc.ising(model, order=3, axes=axes, algorithm='sites',
                     reference_branch="formal" if j > .5 else None)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
