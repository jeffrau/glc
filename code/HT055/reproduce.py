"""Betts, Elliott and Lee (1970), Eqs. [9.1]–[9.7]. Spin-½ XY with unit hopping."""
import glc
import json

# The second cutoff is the highest power of K in log Z, where printed.
lattices = {
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 11),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 10),
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], None),
}
data = {}
for name, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
    calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor({"x": glc.spin([2, 0, 0])})
    data[name] = {"Y": calc.run(threads=6).variance("x").coefficients_text}
    if order:
        thermal = glc.high_temperature(model, order=order, algorithm="abstract_graphs", arithmetic="rational")
        result = thermal.run(threads=6)
        data[name].update(logZ=result.log_partition().coefficients_text,
                          C=result.heat_capacity().coefficients_text)

with open("result.json", "w") as f:
    json.dump(data, f)
