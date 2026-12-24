"""Rushbrooke and Wood, Tables 1–2 and Eq. (10). Response and energy."""
import glc
import json
from math import sqrt

cells = {
    "line": glc.unit_cell([1]),
    "hc": glc.unit_cell([1,0],[.5,sqrt(3)/2],coordinates="fractional"),
    "square": glc.unit_cell([1,0],[0,1]),
    "tri": glc.unit_cell([1,0],[.5,sqrt(3)/2]),
    "diamond": glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional"),
    "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
    "fcc": glc.unit_cell([0,1,1],[1,0,1],[1,1,0]),
}
cells["hc"].add_site([1/3,1/3])  # honeycomb basis
cells["diamond"].add_site([.25,.25,.25])

data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    spin = .5
    m = glc.model(cell,spin=spin)
    m.add_exchange(glc.neighbours(cell),-2)  # −2J Sᵢ·Sⱼ with J = 1
    # Two field derivatives cost two powers beyond the reduced series.
    calc = glc.high_temperature(m,algorithm="abstract_graphs",order=7,arithmetic="rational")
    calc.add_observable("M",glc.spin("z"))
    r = calc.run(threads=1)
    data[name] = [r.susceptibility("M").coefficients_text, r.energy.coefficients_text]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
