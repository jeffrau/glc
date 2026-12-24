"""Jou and Chen. Equal-time transverse fluctuations for nearest-neighbour XXZ magnets."""
import glc
import json

cells = {
    "sc": [[1,0,0], [0,1,0], [0,0,1]],
    "bcc": [[-1,1,1], [1,-1,1], [1,1,-1]],
    "fcc": [[0,1,1], [1,0,1], [1,1,0]],
}
data = {}
for name, vectors in cells.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0,0,0])
    data[name] = []
    # The degree in ζ is at most six. Reserve two couplings for checks.
    for z in [-3,-2,-1,0,1,2,3,.5,-.5]:
        m = glc.model(cell, spin=.5)
        m.add_exchange(glc.neighbours(cell), [[-2,0,0], [0,-2,0], [0,0,-2*z]])
        calc = glc.high_temperature(m, order=7, algorithm="abstract_graphs")
        calc.add_static_structure_factor({"x": glc.spin([2,0,0])})  # Variance of 2Sˣ per site.
        r = calc.run(threads=4)
        assert r["algorithm"] == "abstract_graphs"
        data[name].append([z, r.variance("x").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
