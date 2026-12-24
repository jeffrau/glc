"""Cluster expansion for dimerized spin systems"""
import json

import glc

# The coupling scans locate both boundaries of the incommensurate regime.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
for name, j, j2, order in [('edge0_0', 2, 1, 6), ('edge0_1', 1, 1, 6), ('edge0_2', 3, 1, 6), ('edge0_4', 4, 1, 6),
 ('edge0_5', -1, 1, 6), ('edge0_6', 5, 1, 6), ('edge1_0', 2, 1, 6), ('edge1_1', 1.5, 1, 6),
 ('edge1_2', 2.5, 1, 6), ('edge1_3', 1, 1, 6), ('edge1_4', 3, 1, 6), ('edge1_5', 0.5, 1, 6),
 ('edge1_6', 3.5, 1, 6), ('sign0_0', 0.11766886711120605, 0.0625, 7),
 ('sign0_1', 0.06060745567083359, 0.03125, 7), ('sign0_2', 0.030769319040700793, 0.015625, 7),
 ('sign1_0', 0.11766743659973145, 0.0625, 7), ('sign1_1', 0.060607410967350006, 0.03125, 7),
 ('sign1_2', 0.03076931764371693, 0.015625, 7)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], j)
    model.add_exchange(a, a, [1], j2)
    model.add_exchange(b, b, [1], j2)
    calc = glc.local_product(model, order=order, blocks=[[a, b]])
    calc.add_excitations()
    data[name] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
calc = glc.local_product(model, order=6, blocks=[[a, b]])
calc.add_excitations()
data['edge0_3'] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
