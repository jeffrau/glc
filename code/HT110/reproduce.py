"""Tχ is the uniform spin variance because total Sz is conserved."""
import json
import glc

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
grid = {}
for spin in (.5,1):
    for j1,j2 in ([(1,0),(0,1),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1),(1,3),(1,-3),(3,2)] if spin==.5 else [(1,0),(0,1),(1,1),(-1,1)]):
        m = glc.model(cell, spin=spin)
        if j1:
            m.add_exchange(glc.neighbours(cell), j1)
        if j2:
            m.add_exchange(glc.neighbours(cell, shell=2), j2)
        c = glc.high_temperature(m, order=9, algorithm="abstract_graphs", arithmetic="rational",
                                 limits={"max_clusters":5000000})
        c.add_static_structure_factor({"z":glc.spin("z")})
        s = c.run(threads=8).variance("z", momentum=[0,0])
        grid[f"{spin},{j1},{j2}"] = list(s.coefficients_text)
with open("result.json","w") as f:
    json.dump(grid,f)
