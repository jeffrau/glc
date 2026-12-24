"""Dimerized spin-1/2 chain. Sweep frustration J₂ in units of the dimer exchange."""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
data = {}
for name, order, grid in [("dispersion", 6, [-2, 0, 1, 10, 2, 4, 6, 8]),
                          ("energy", 10, [-2, -5, -6, -8, 0, 1, 2, 4, 5, 6, 8])]:
    for i in grid:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(b, a, [1], 1)
        for site in (a, b):
            model.add_exchange(site, site, [1], i/8)
        calc = glc.local_product(model, order=order, blocks=[[a, b]])
        if name == "dispersion":
            calc.add_excitations()
        data[f"{name}_{i}"] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
