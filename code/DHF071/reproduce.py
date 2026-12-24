"""Modified orthogonal dimers. Fig. 6 predicts the leading bandwidth varies as (x - y)^6."""
import json

import glc

cell = glc.unit_cell([1, 1, 0], [-1, 1, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
a, b = cell.add_site([-0.5, 0]), cell.add_site([0.5, 0])
c, d = cell.add_site([1, -0.5]), cell.add_site([1, 0.5])
edges = glc.neighbours(cell)
data = {}
# Seven ratios determine the degree-six polynomial. Two more test the interpolation.
for i in range(-4, 5):
    ratio = i/4  # y/x = J3/J2
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(edges, 1)  # J2, the short edges in Fig. 1.
    # J3 joins the farther end of each dimer to both spins of its neighbour.
    for site in (c, d):
        model.add_exchange(a, site, [0, 0], ratio)
        model.add_exchange(b, site, [-1, 1], ratio)
    for site in (a, b):
        model.add_exchange(site, d, [0, 1], ratio)
        model.add_exchange(site, c, [-1, 0], ratio)

    calc = glc.local_product(model, order=6, blocks=[[a, b], [c, d]])
    calc.add_excitations()
    result = calc.run(threads=3)  # Share the dimer clusters across workers.
    # (0,0) and (π,0) in the paper, expressed in reciprocal cell coordinates.
    data[i] = result.band_branches([[0, 0], [0.5, -0.5]])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
