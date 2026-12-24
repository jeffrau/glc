"""Domb and Sykes, extra susceptibility coefficient a₆."""
import glc
import json
from math import sqrt

cells = {
    "line": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0],[0,1]),
    "tri": glc.unit_cell([1,0],[.5,sqrt(3)/2]),
    "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
    "fcc": glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),
}

data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    spin = .5
    m = glc.model(cell,spin=spin)
    m.add_exchange(glc.neighbours(cell),-2)  # −2J Sᵢ·Sⱼ with J = 1
    # Two field derivatives cost two powers beyond the reduced series.
    # The eighth-order FCC field clusters exceed the default 100,000 cluster limit.
    calc = glc.high_temperature(m,algorithm="abstract_graphs",order=8,arithmetic="rational",limits=dict(max_clusters=1_500_000))
    calc.add_observable("M",glc.spin("z"))
    r = calc.run(threads=1)
    data[name] = r.susceptibility("M").coefficients_text

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
