"""DHF062, Fig. S3. Pinwheel kagome triplet spectra to first order, J1 = 1."""
import json
from math import sqrt

import glc

# Six inner hexagon vertices and the six triangle tips in Fig. 1b.
cell = glc.unit_cell([4, 0], [2, 2*sqrt(3)], coordinates="fractional")
ring = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
inner = [cell.add_site([x/4, y/4]) for x, y in ring]
outer = [cell.add_site([(x+u)/4, (y+v)/4])
         for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1])]


# Counterclockwise bonds around every triangle. Inward arrows reverse on
# down triangles, so in this orientation only the planar DM sign alternates.
def exchange(j, bond, dz, dp):
    x, y, _ = bond.vector
    u, v, w = -j*dp*y, j*dp*x, -j*dz
    return [[j, w, -v], [-w, j, u], [v, -u, j]]


data = {}
for name, j4, dz, dp in [("flat", .95, 0, 0), ("a", .55, 0, 0),
                         ("b", .55, .09, 0), ("c", .55, .18, 0), ("green", .55, .18, .18)]:
    model = glc.model(cell, spin=0.5)
    reference = {}
    # Four inequivalent exchange bonds per arm, each listed once.
    for i, (a, b) in enumerate(zip(inner, outer)):
        c = inner[(i+1) % 6]
        planar = dp if i % 2 else -dp
        rung = cell.bond(a, b, [0, 0])
        # The physical J1 bond includes DM. Only its Heisenberg part enters H0.
        term = model.add_exchange(rung, exchange(1, rung, dz, planar))
        reference[term] = 1
        # J2 runs around the central hexagon. J3 joins tips of adjacent pinwheels.
        for j, bond, d in [(.95, cell.bond(c, a, [0, 0]), planar),
                           (j4, cell.bond(b, c, [0, 0]), planar),
                           (.85, cell.bond(b, outer[(i+2) % 6], ring[i]), -planar)]:
            model.add_exchange(bond, exchange(j, bond, dz, d))

    calc = glc.local_product(model, blocks=list(zip(inner, outer)), order=1,
                             reference_exchanges=reference)
    calc.add_excitations()
    data[name] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
