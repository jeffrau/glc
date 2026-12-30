"""Betts, Elliott and Lee (1969), pp. 150–151. Spin-½ XY with unit hopping on FCC."""
import glc
import json

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational")
result = calc.run(threads=6)

with open("result.json", "w") as f:
    json.dump({"logZ": result.log_partition().coefficients_text,
               "C": result.heat_capacity().coefficients_text}, f)
