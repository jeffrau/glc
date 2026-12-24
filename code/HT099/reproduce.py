"""Dalton, Appendices 1–5. Two-shell Ising and Heisenberg magnets at spin half."""
import glc
import json
from math import sqrt

cells = {
    "fcc": glc.unit_cell([0,1,1], [1,0,1], [1,1,0]),
    "sc": glc.unit_cell([1,0,0], [0,1,0], [0,0,1]),
    "bcc": glc.unit_cell([-1,1,1], [1,-1,1], [1,1,-1]),
    "tr": glc.unit_cell([1,0], [.5,sqrt(3)/2]),
    "sq": glc.unit_cell([1,0], [0,1]),
}
grid = [(1,0),(0,1),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1)]
data = {}
for lattice,cell in cells.items():
    cell.add_site([0,0,0])
    shells = glc.neighbours(cell), glc.neighbours(cell,2)
    for kind in ("Ising","Heisenberg"):
        samples = []
        for a,b in grid:
            m = glc.model(cell,spin=.5)
            for shell,k in zip(shells,(a,b)):
                if k:
                    j = -4*k  # Each undirected bond in Dalton's convention.
                    m.add_exchange(shell,j if kind=="Heisenberg" else [[0,0,0],[0,0,0],[0,0,j]])
            c = glc.high_temperature(m,order=7,algorithm="abstract_graphs",arithmetic="rational")
            c.add_observable("z",glc.spin("z"))
            r = c.run(threads=4)
            assert r["algorithm"] == "abstract_graphs"
            samples.append([a,b,r.log_partition().coefficients_text[:7],r.susceptibility("z").coefficients_text[1:]])
        data[f"{lattice}/{kind}"] = samples

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
