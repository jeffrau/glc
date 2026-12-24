"""Spin-half FCC XY fourth equal-time magnetization fluctuation through K⁶."""
import glc
import json

cell = glc.unit_cell([0,1,1], [1,0,1], [1,1,0])
cell.add_site([0,0,0])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), [[-2,0,0], [0,-2,0], [0,0,0]])
# Additional space for seven-site FCC supports.
c = glc.high_temperature(m, order=6, arithmetic="quad", limits={"max_clusters":12_000_000})
c.add_cumulants({"x":glc.spin([2,0,0])}, orders=[4])
s = c.run(threads=4).to_decimal_dict()["series"]["cumulant_0_4_per_site"]
with open("result.json", "w") as f:
    json.dump({"fcc_Y2":s["coefficients"]}, f, default=str, allow_nan=False)
