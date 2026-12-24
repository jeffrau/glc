"""On the dynamics of coupled S=1/2 antiferromagnetic zig-zag chains"""
import json

import glc

# Two independent grids resolve powers of the two zigzag-chain couplings.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
for name, j, j2 in [('zig0_0', -1, 0.5), ('zig0_1', -0.5, 0.75), ('zig0_2', 0.5, 1.25), ('zig0_3', 1, 1.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], j)
    model.add_exchange(a, a, [1], j2)
    model.add_exchange(b, b, [1], j2)
    calc = glc.local_product(model, order=3, blocks=[[a, b]])
    calc.add_excitations()
    data[name] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
for name, j in [('zig1_0', -0.25), ('zig1_1', 0.25), ('zig1_2', 0.75), ('zig1_3', 1.25)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], 1)
    model.add_exchange(a, a, [1], j)
    model.add_exchange(b, b, [1], j)
    # Compare with the unpruned finite basis in this control calculation.
    limits = dict(compact_states=False, selection_rules=False, split_components=False, local_graphs=False)
    calc = glc.local_product(model, order=3, blocks=[[a, b]], limits=limits)
    calc.add_excitations()
    data[name] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
