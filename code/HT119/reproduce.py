"""All displacements of the linear, square and cubic moments."""
import json
import glc

cells = {
    "line": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0],[0,1]),
    "sc": glc.unit_cell([1,0,0],[0,1,0],[0,0,1]),
}
data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    for z in (0,.5,1,1.5,2):  # sufficient to separate the even powers of J∥
        m = glc.model(cell,spin=.5)
        m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,-2*z]])
        c = glc.frequency_moments(m,order=10 if name=="line" else 8)
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        data[f"{name},{z}"] = r["frequency_moments"]["covariance"]  # all displacements

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
