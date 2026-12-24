import json
import glc

cell = glc.unit_cell([1, 0], [0.5, 3**0.5 / 2])
cell.add_site([0, 0])
bonds = glc.neighbours(cell)
with open("grid.json") as f:
    grid = json.load(f)

data = {}
for x in grid:
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    model.add_exchange(bonds, [[-4*x, 0, 0], [0, 0, 0], [0, 0, 0]])
    calc = glc.nlce(model, ground_state=True, expansion=glc.bonds(), order=4)
    calc.add_observable("chi", glc.spin([2, 0, 0]))
    calc.add_observable("curvature", glc.bond_operator(bonds, [[4, 0, 0], [0, 0, 0], [0, 0, 0]]))
    result = calc.run(threads=1)
    data[x] = {name: [result.susceptibility(name).at_order(n)[0] for n in range(1, 5)]
               for name in ("chi", "curvature")}

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
