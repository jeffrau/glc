"""Dimerization correction in a staggered ladder, Eqs. (5) and (17)."""
import json

import glc

cell = glc.unit_cell([1])
a, b, c, d = [cell.add_site([x]) for x in (0, 0, 0.5, 0.5)]
data = {}
for name, delta in [("uniform", 0), ("staggered", 0.5), ("snake", 1)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(c, d, [0], 1)
    # Two rungs per cell. The legs alternate in opposite phases.
    model.add_exchange(a, c, [0], 1 - delta)
    model.add_exchange(b, d, [0], 1 + delta)
    model.add_exchange(c, a, [1], 1 + delta)
    model.add_exchange(d, b, [1], 1 - delta)

    calc = glc.local_product(model, blocks=[[a, b], [c, d]], order=3)
    calc.add_excitations()
    data[name] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
