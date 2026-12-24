"""Kitaev, Sec. 5.1. Fourth-order plaquette coupling in the two uniform flux sectors."""
import json
import glc

def hop(t):
    # A sublattice phase rotation makes the hopping real. XY exchange 2t gives hopping t.
    return [[2*t, 0, 0], [0, 2*t, 0], [0, 0, 0]]

data = {}
for z in [1, -1, 0.5]:
    for y in [0.5, 1, 1.5]:  # Jx = lambda and Jy = y lambda.
        for sector, signs in [("free", [1]), ("full", [1, -1])]:
            # Alternating x links reverse the flux on every hexagon.
            n = len(signs)
            cell = glc.unit_cell([1, 0], [0, n])
            dimers = [(cell.add_site([0, j]), cell.add_site([0.25, j])) for j in range(n)]
            model = glc.model(cell, spin=0.5, field=[0, 0, 8])
            strong = []
            for j, (a, b) in enumerate(dimers):
                strong.append(model.add_exchange(a, b, [0, 0], hop(2*z)))
                model.add_exchange(a, b, [1, 0], hop(2*signs[j]))
                model.add_exchange(a, dimers[(j+1) % n][1], [0, (j+1)//n], hop(2*y))

            # Expand the lower one-flip band about the isolated z dimers.
            calc = glc.local_product(model, blocks=dimers, strong=strong, order=4)
            calc.add_excitations(momenta=[])
            data[f"{z}_{y}_{sector}"] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
