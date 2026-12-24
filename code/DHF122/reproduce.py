"""BiCu₂PO₆, Fig. 1 and Sec. VI. Two inequivalent rungs per repeat."""
import json
import glc

cell = glc.unit_cell([1])
a, b, c, d = [cell.add_site([i/4]) for i in range(4)]
rungs = [cell.bond(a, b, [0]), cell.bond(c, d, [0])]
legs = [cell.bond(a, c, [0]), cell.bond(c, a, [1]),
        cell.bond(b, d, [0]), cell.bond(d, b, [1])]

data = []
# Separate J₁, J₂ and J₂′ and their mixed terms. Last point is Fig. 10.
for j, k, p, rung in [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 0, 1),
                      (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, .5, .75)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(rungs, rung)
    model.add_exchange(legs, j)
    # Cu(1) and Cu(2) alternate on both legs.
    for u in (a, b, c, d):
        model.add_exchange(u, u, [1], k if u in (a, d) else p)
    calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=2)
    calc.add_excitations()
    r = calc.run(threads=1)
    data.append([j, k, p, rung, r.to_dict()["hopping"]])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
