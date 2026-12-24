"""Table I. Set longitudinal J to one. Each ordered bond occurs twice in Eq. (2.1)."""
import json
import glc

cells = {
    "chain": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0], [0,1]),
    "sc": glc.unit_cell([1,0,0], [0,1,0], [0,0,1]),
    "bcc": glc.unit_cell([-1,1,1], [1,-1,1], [1,1,-1]),
}
data = {}
for name, cell in cells.items():
    cell.add_site([0,0,0])
    data[name] = {}
    for x in (0, 1, 2, 3, -0.5):
        model = glc.model(cell, spin=0.5)
        t = int(-2*x)
        model.add_exchange(glc.neighbours(cell), [[t,0,0], [0,t,0], [0,0,-2]])
        c = glc.high_temperature(model, order=8, arithmetic="rational", symmetry=True,
                                 limits={"max_clusters": 1500000})
        c.add_observable("z", glc.spin("z"))
        data[name][str(x)] = c.run(threads=4).susceptibility("z").coefficients_text
with open("result.json", "w") as f:
    json.dump(data, f)
