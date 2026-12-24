"""Random-exchange quantum Heisenberg chains"""
import json

import glc

# Sample both exchange signs and the random chains for the disorder averages.
data = {}
cell = glc.unit_cell([1])
a = cell.add_site([0])
for name, spin, j, order in [('chain_1_-1', 0.5, -1, 12), ('chain_2_-1', 1, -1, 9), ('chain_2_1', 1, 1, 9),
 ('heisenberg_chain', 0.5, 1, 15)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), j)
    calc = glc.high_temperature(model, order=order)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1])
sites = [cell.add_site([0]) for _ in range(32)]
for name, spin in [('random_chain_1', 0.5), ('random_chain_2', 1)]:
    model = glc.model(cell, spin=spin)
    for i, k, *shift in [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (10, 11, 0), (14, 15, 0), (15, 16, 0),
     (18, 19, 0), (20, 21, 0), (23, 24, 0), (24, 25, 0), (25, 26, 0), (27, 28, 0), (29, 30, 0),
     (30, 31, 0)]:
        model.add_exchange(sites[i], sites[k], shift, 1)
    for i, k, *shift in [(5, 6, 0), (6, 7, 0), (7, 8, 0), (8, 9, 0), (9, 10, 0), (11, 12, 0), (12, 13, 0), (13, 14, 0),
     (16, 17, 0), (17, 18, 0), (19, 20, 0), (21, 22, 0), (22, 23, 0), (26, 27, 0), (28, 29, 0),
     (31, 0, 1)]:
        model.add_exchange(sites[i], sites[k], shift, -1)
    calc = glc.high_temperature(model, order=7)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
