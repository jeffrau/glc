"""Eqs. (2.3), (2.4), (2.6). Spin-half XY fluctuations in zero field."""
import glc
import json
from math import sqrt

data = {}
for lattice, b in [("square",[0,1]), ("triangular",[.5,sqrt(3)/2])]:
    cell = glc.unit_cell([1,0], b)
    cell.add_site([0,0])
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell), [[-2,0,0], [0,-2,0], [0,0,0]])
    probes = {"x":glc.spin([2,0,0])}
    c = glc.high_temperature(m, order=9, algorithm="abstract_graphs", arithmetic="rational")
    c.add_static_structure_factor(probes)
    s = c.run(threads=4).variance("x", momentum=[0,0])
    data[lattice+"_Y0"] = s.coefficients_text
    if lattice == "triangular":
        c = glc.high_temperature(m, order=7, arithmetic="quad")
        c.add_cumulants(probes, orders=[4])
        s = c.run(threads=4).to_decimal_dict()["series"]["cumulant_0_4_per_site"]
        data[lattice+"_Y2"] = s["coefficients"]

with open("result.json", "w") as f:
    json.dump(data, f, default=str, allow_nan=False)
