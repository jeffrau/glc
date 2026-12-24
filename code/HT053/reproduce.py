"""Takagi model. The third level is inert, and both chemical fields vanish."""
import glc
import json
from math import sqrt

data = {}
for name,cell,origin in [
        ("sc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),[0,0,0]),
        ("bcc",glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),[0,0,0]),
        ("tri",glc.unit_cell([1,0],[.5,sqrt(3)/2]),[0,0]),
        ("fcc",glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),[0,0,0])]:
    m = glc.model(cell)
    # Two active levels and one vacancy. X and Y are Pauli operators on the doublet.
    x = [[0,1,0],[1,0,0],[0,0,0]]
    y = [[0,-1j,0],[1j,0,0],[0,0,0]]
    a = m.add_local([[0]*3 for _ in range(3)],{"X":x,"Y":y},origin)
    bonds = glc.neighbours(cell)
    for op in ("X","Y"):
        m.add_product(bonds,op,op,-.5)
    c = glc.high_temperature(m,order=4)
    c.add_static_structure_factor({"x":glc.operator(a,"X")})
    r = c.run(threads=1)
    data[name] = [r.energy_per_cell.coefficients,r.variance("x",momentum=origin,per="cell").coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
