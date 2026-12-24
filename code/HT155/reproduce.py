"""General-spin polynomials for c₆ and a₇ at S = ½ and 1."""
import glc
import json
from math import sqrt

cells = {
    "square": glc.unit_cell([1,0],[0,1]),
    "tri": glc.unit_cell([1,0],[.5,sqrt(3)/2]),
    "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
    "fcc": glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),
}

data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    for spin in (.5, 1):
        m = glc.model(cell,spin=spin)
        m.add_exchange(glc.neighbours(cell),-2)  # −2J Sᵢ·Sⱼ with J = 1
        calc = glc.high_temperature(m,order=9,algorithm="abstract_graphs",arithmetic="rational",limits=dict(max_clusters=6_000_000))
        calc.add_observable("M",glc.spin("z"))
        r = calc.run(threads=8)
        data[f"{name},{spin}"] = [v.coefficients_text for v in (r.susceptibility("M"),r.heat_capacity())]
    
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
