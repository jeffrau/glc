"""Ground state of the spin-1/2 kagome-lattice Heisenberg antiferromagnet"""
import json

import glc

data = {}
# Weak edges are (first spin, second spin, cell x, cell y). Adjacent pairs are strong dimers.
honeycomb = [(3, 0, 0, 0), (4, 1, 0, 0), (5, 2, 0, 0), (7, 0, 0, 0), (7, 3, 0, 0), (9, 1, 0, 0),
 (9, 4, 0, 0), (11, 2, 0, 0), (11, 5, 0, 0), (13, 6, 0, 0), (12, 10, 0, -1), (14, 8, -1, 0),
 (15, 10, 0, -1), (15, 12, 0, 0), (16, 6, 0, 0), (17, 8, -1, 0), (16, 13, 0, 0),
 (17, 14, 0, 0), (19, 0, 0, 0), (19, 1, 0, 0), (18, 14, 1, 0), (18, 15, 1, 0), (21, 2, 0, 0),
 (21, 3, 0, 0), (20, 16, 0, 0), (20, 17, 0, 0), (22, 8, -1, 0), (22, 9, -1, 0), (24, 20, 0, 0),
 (24, 21, 0, 0), (24, 23, 0, 0), (25, 23, 0, 0), (26, 4, 0, 0), (26, 5, 0, 0), (27, 12, 0, 1),
 (27, 13, 0, 1), (28, 22, 0, 0), (28, 23, 0, 0), (29, 26, -1, 0), (29, 27, -1, 0),
 (30, 10, 0, 0), (30, 11, 0, 0), (30, 25, 0, 0), (31, 25, 0, 0), (33, 6, -1, 1),
 (33, 7, -1, 1), (32, 28, 0, 0), (32, 29, 0, 0), (35, 18, -1, 1), (35, 19, -1, 1),
 (34, 31, 0, 0), (35, 31, 0, 0), (34, 32, 0, 0), (34, 33, 0, 0)]
stripe = [(7, 4, 0, 0), (7, 5, 0, 0), (10, 1, 0, 0), (11, 1, 0, 0), (10, 2, 0, 0), (10, 3, 0, 0),
 (12, 9, 0, -1), (14, 6, 0, 0), (14, 7, 0, 0), (16, 8, 0, 0), (16, 9, 0, 0), (16, 15, 0, 0),
 (17, 15, 0, 0), (18, 11, 0, 0), (19, 11, 0, 0), (18, 12, 0, 0), (18, 13, 0, 0), (20, 3, 0, 0),
 (21, 3, 0, 0), (20, 5, 0, 0), (22, 5, 0, 0), (23, 4, 1, 0), (22, 20, 0, 0), (24, 14, 0, 0),
 (24, 15, 0, 0), (25, 22, 0, 0), (25, 23, 0, 0), (27, 8, 1, -1), (26, 13, 0, 0),
 (26, 17, 0, -1), (27, 17, 0, -1), (29, 0, 1, 0), (29, 1, 1, 0), (28, 19, 0, 0),
 (29, 19, 0, 0), (28, 21, 0, 0), (30, 0, 1, 0), (31, 0, 1, 0), (31, 9, 1, -1), (30, 13, 0, 0),
 (31, 12, 1, 0), (30, 26, 0, 0), (32, 2, 1, 0), (33, 2, 1, 0), (33, 4, 1, 0), (32, 21, 0, 0),
 (33, 23, 0, 0), (32, 28, 0, 0), (34, 6, 1, 0), (35, 6, 1, 0), (35, 8, 1, 0), (34, 24, 0, 0),
 (34, 25, 0, 0), (35, 27, 0, 1)]

# Spin pairs used in the bond-energy measurements.
probes = {'A': [(2, 3, 0, 0)], 'B': [(2, 5, 0, 0)], 'C': [(1, 9, 0, 0)], 'D': [(8, 9, 0, 0)]}

# Group equivalent finite clusters.
jobs = [('honeycomb', honeycomb, 5), ('stripe', stripe, 5), ('finite', honeycomb, 5),
 ('bands', honeycomb, 2), ('full', honeycomb, 2), ('A', honeycomb, 3), ('B', honeycomb, 3),
 ('C', honeycomb, 3), ('D', honeycomb, 3)]
for name, edges, order in jobs:
    size = 36
    cell = glc.unit_cell([1, 0], [0, 1])
    sites = [cell.add_site([0, 0]) for _ in range(size)]
    dimers = [sites[i:i+2] for i in range(0, size, 2)]
    model = glc.model(cell, spin=0.5)
    for a, b in dimers:
        model.add_exchange(a, b, [0, 0], 1)
    for i, j, *delta in edges:
        shift = [0, 0] if name.startswith("finite") else delta  # Fold the torus.
        model.add_exchange(sites[i], sites[j], shift, 1)
    limits = dict(max_clusters=5_000_000, worker_batch_size=256)
    if name.startswith("full"):  # Independent unpruned finite-basis check.
        limits.update(local_graphs=False, compact_states=False, selection_rules=False, split_components=False)
    calc = glc.local_product(model, blocks=dimers, order=order, limits=limits)
    if name in ['bands', 'full']:
        calc.add_excitations()
    if name in probes:
        terms = [glc.product(cell.bond(sites[i], sites[j], shift), axis, axis)
                 for i, j, *shift in probes[name] for axis in ("sx", "sy", "sz")]
        calc.add_observable("correlation", glc.components(terms))
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
