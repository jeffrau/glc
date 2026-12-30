"""Betts and Grundke (1980), Eqs. [2.2]–[2.5] and Table 1. Spin-½ XY with unit hopping."""
import glc
import json

data = {}
for name, vectors in [("sc", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                      ("bcc", [[-1, 1, 1], [1, -1, 1], [1, 1, -1]])]:
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
    calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor({"s": glc.spin([2, 0, 0])})
    pairs = calc.run(threads=6).connected_correlations("s", "s")
    data[name] = [[d, list(map(str, row))] for d, row in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
