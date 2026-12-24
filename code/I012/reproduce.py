"""Stripe-ordered square lattice, doubled along x. J1a = 1."""
import json
import glc

cell = glc.unit_cell([2, 0, 0], [0, 1, 0], [0, 0, 3], dimension=2)
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
data = {}
for spin in [0.5, 1]:
    for j, k in [(-.2, .4), (0., .4), (.2, .4), (.2, .9), (.8, 1.4)]:
        model = glc.model(cell, spin=spin)
        for dx in [0, -1]:
            model.add_exchange(a, b, [dx, 0], 1)
            for dy in [1, -1]:
                model.add_exchange(a, b, [dx, dy], k)
        if j:
            for site in (a, b):
                model.add_exchange(site, site, [0, 1], j)
        # Eight-fold coordination requires more than the usual 100,000 clusters.
        calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=8, algorithm="sites",
                         symmetry=True, limits=dict(max_clusters=2_000_000))
        calc.add_excitations()
        result = calc.run(threads=12)
        # The x cell is twice as long. Both directions give k in units of 2π.
        data[f"{spin}_{j}_{k}"] = [result.band_branches([[0, 0]], direction=d)[0]
                             for d in ([2, 0], [0, 1])]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
