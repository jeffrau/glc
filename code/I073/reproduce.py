"""Field dependence of the magnetization for the spin-ladder material Cu2(C5H12N2)2Cl4"""
import json

import glc

# Sample the leg coupling at fixed rung exchange to resolve the powers in Tχ.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
for name, j in [('grid_ladder_0', 0), ('grid_ladder_1', 1), ('grid_ladder_2', -1), ('grid_ladder_3', 0.5),
 ('grid_ladder_4', -0.5), ('grid_ladder_5', 0.875), ('grid_ladder_6', -0.875),
 ('grid_ladder_7', 0.25), ('grid_ladder_8', -0.25), ('grid_ladder_9', 0.75)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1], j)
    model.add_exchange(b, b, [1], j)
    model.add_exchange(a, b, [0], 1)
    calc = glc.high_temperature(model, order=11)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
