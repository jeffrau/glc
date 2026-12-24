"""Square bilayer in rung units. β = J3/J1, α = J2/J1 as in Fig. 3."""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])
data = {}
for kappa in (0.3, 0.4, 0.5, 0.6, 0.7):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    for site in [a, b]:
        for shift in ([1, 0], [0, 1]):
            model.add_exchange(site, site, shift, 1)
        for shift in ([1, 1], [1, -1]):
            model.add_exchange(site, site, shift, kappa)
    # Four in-plane directions double the coordination and increase the cluster count.
    calc = glc.local_product(model, blocks=[[a, b]], order=6, symmetry=True,
                             limits=dict(max_clusters=6_000_000))
    calc.add_excitations(momenta=[[0.5, 0.5], [0.5, 0]])
    result = calc.run(threads=10)
    data[kappa] = result.to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
