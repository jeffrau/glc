"""Equal-time fluctuation in a transverse field on three cubic lattices."""
import glc
import json

cells = {"sc":([1,0,0],[0,1,0],[0,0,1]),
         "bcc":([-1,1,1],[1,-1,1],[1,1,-1]),
         "fcc":([0,1,1],[1,0,1],[1,1,0])}
data = {}
cells["chain"] = ([1],)
# Set K = β and h = slope × β. Separate field powers by changing the slope.
jobs = [
    ('sc', 10, [0]),
    ('bcc', 10, [0]),
    ('fcc', 8, [0]),
    ('sc', 8, [1, 2, 3, 4]),
    ('bcc', 7, [1, 2, 3, 4]),
    ('fcc', 6, [1, 2, 3]),
    ('chain', 10, [0, 1, 2, 3, 4, 5]),
]
for name, order, slopes in jobs:
    cell = glc.unit_cell(*cells[name])
    cell.add_site([0]*len(cells[name]))
    for slope in slopes:
        model = glc.model(cell,spin=.5,field=[2*slope,0,0])
        model.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-4]])
        calc = glc.high_temperature(model,order=order,algorithm="abstract_graphs",
                                    limits=dict(max_clusters=2_000_000))
        calc.add_static_structure_factor({"z":glc.spin([0,0,2])})
        data[f"{name},{slope}"] = calc.run(threads=2).variance("z").coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
