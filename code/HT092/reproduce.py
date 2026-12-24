"""Brown and Luttinger, Eqs. (8)–(11). The hexagonal layer is triangular."""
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
    for spin in (.5,1,1.5,2,2.5,3):
        m = glc.model(cell,spin=spin)
        m.add_exchange(glc.neighbours(cell),-2)  # −2J Sᵢ·Sⱼ with J = 1
        # Two field derivatives cost two powers beyond the reduced series.
        calc = glc.high_temperature(m,algorithm=("abstract_graphs" if spin in (.5,1) else "clusters"),order=6)
        calc.add_observable("M",glc.spin("z"))
        r = calc.run(threads=1)
        data[f"{name},{spin}"] = r.susceptibility("M").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
