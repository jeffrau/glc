"""Triplet and singlet excitations in the valence bond crystal phase of the kagome lattice Heisenberg model"""
import json

import glc

data = {}
# Weak edges are (first spin, second spin, cell x, cell y). Adjacent pairs are strong dimers.
pinwheel = [(2, 0, 0, 0), (2, 1, 0, 0), (7, 1, 0, 0), (6, 4, 0, 0), (8, 3, 0, 0), (9, 3, 0, 0),
 (8, 5, 0, -1), (10, 5, 0, -1), (10, 8, 0, 0), (12, 1, 0, 0), (12, 7, 0, 0), (13, 9, 0, 0),
 (14, 6, 0, 0), (14, 7, 0, 0), (15, 10, 0, 1), (15, 11, 0, 1), (16, 9, 0, 0), (17, 11, 0, 0),
 (16, 13, 0, 0), (18, 12, 0, 0), (18, 13, 0, 0), (20, 14, 0, 0), (20, 15, 0, 0),
 (21, 18, 0, 0), (21, 19, 0, 0), (23, 0, 1, -1), (22, 11, 0, 0), (22, 17, 0, 0),
 (24, 16, 0, 0), (24, 17, 0, 0), (26, 20, 0, 0), (26, 21, 0, 0), (27, 22, 0, 1),
 (27, 23, 0, 1), (28, 19, 0, 0), (29, 19, 0, 0), (28, 24, 0, 0), (28, 25, 0, 0), (31, 2, 1, 0),
 (31, 3, 1, 0), (30, 26, 0, 0), (30, 27, 0, 0), (32, 0, 1, -1), (33, 4, 1, -1), (33, 6, 1, -1),
 (32, 23, 0, 0), (32, 25, 0, 0), (33, 25, 0, 0), (35, 4, 1, -1), (35, 5, 1, -1),
 (34, 29, 0, 0), (35, 29, 0, 0), (34, 30, 0, 0), (34, 31, 0, 0)]
blue = [(2, 0, 0, 0), (2, 1, 0, 0), (7, 1, 0, 0), (6, 4, 0, 0), (8, 3, 0, 0), (9, 3, 0, 0),
 (8, 5, 0, -1), (10, 5, 0, -1), (10, 8, 0, 0), (12, 1, 0, 0), (12, 7, 0, 0), (13, 9, 0, 0),
 (14, 6, 0, 0), (14, 7, 0, 0), (15, 10, 0, 1), (15, 11, 0, 1), (16, 9, 0, 0), (17, 11, 0, 0),
 (16, 13, 0, 0), (18, 12, 0, 0), (18, 13, 0, 0), (20, 14, 0, 0), (20, 15, 0, 0),
 (20, 19, 0, 0), (21, 19, 0, 0), (23, 0, 1, -1), (22, 11, 0, 0), (22, 17, 0, 0),
 (24, 16, 0, 0), (24, 17, 0, 0), (26, 18, 0, 0), (26, 19, 0, 0), (27, 24, 0, 0),
 (27, 25, 0, 0), (28, 21, 0, 0), (29, 21, 0, 0), (28, 22, 0, 1), (28, 23, 0, 1),
 (31, 4, 1, -1), (31, 5, 1, -1), (30, 26, 0, 0), (30, 27, 0, 0), (32, 0, 1, -1),
 (33, 4, 1, -1), (33, 6, 1, -1), (32, 23, 0, 0), (32, 25, 0, 0), (33, 25, 0, 0), (35, 2, 1, 0),
 (35, 3, 1, 0), (34, 29, 0, 0), (35, 29, 0, 0), (34, 30, 0, 0), (34, 31, 0, 0)]

# Spin pairs used in the bond-energy measurements.
probes = {'bulk_A': [(10, 11, 0, 0)], 'bulk_B': [(11, 17, 0, 0)], 'bulk_A_blue': [(10, 11, 0, 0)]}

# Group equivalent finite clusters.
jobs = [('bulk_A', pinwheel, 8), ('bulk_B', pinwheel, 6), ('bulk_A_blue', blue, 7),
 ('bulk_e', pinwheel, 8), ('bulk_gap', pinwheel, 7), ('bulk_blue', blue, 7),
 ('bulk_full', blue, 5), ('finite_e', pinwheel, 8), ('finite_gap', pinwheel, 7),
 ('finite_blue', blue, 7), ('finite_full', blue, 5)]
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
    if name == "bulk_A":  # Larger cache and batches for the eighth-order bond insertion.
        limits.update(worker_batch_size=1024, kernel_cache_bytes=1024**3)
    if name.endswith("full"):  # Independent unpruned gap check.
        limits.update(local_graphs=False, compact_states=False, selection_rules=False)
    calc = glc.local_product(model, blocks=dimers, order=order, limits=limits)
    if name in ['bulk_gap', 'bulk_blue', 'bulk_full', 'finite_gap', 'finite_blue', 'finite_full']:
        calc.add_excitations()
    if name in probes:
        terms = [glc.product(cell.bond(sites[i], sites[j], shift), axis, axis)
                 for i, j, *shift in probes[name] for axis in ("sx", "sy", "sz")]
        calc.add_observable("correlation", glc.components(terms))
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=16 if name == "bulk_A" else 8).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
