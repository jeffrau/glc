"""Opechowski, Eqs. (2), (45), (54) and p. 195. Use J = 1 in spin units."""
import glc
import json
from math import sqrt

cells = {
    "fcc":glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),
    "hcp":glc.unit_cell([1,0,0],[.5,sqrt(3)/2,0],[0,0,sqrt(8/3)],coordinates="fractional"),
    "sc":glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
    "diamond":glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional"),
}
cells["hcp"].add_site([1/3,1/3,.5])
cells["diamond"].add_site([.25,.25,.25])

data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),-2)  # −σ·σ/2, omit the constant shift
    c = glc.high_temperature(m,algorithm="abstract_graphs",order=6,arithmetic="rational")
    c.add_observable("M",glc.spin([0,0,2]))
    r = c.run(threads=1)
    data[name] = [t.coefficients_text for t in (r.log_partition(),r.susceptibility("M"))]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
