"""BCC pair correlations through moment eight."""
import json
import glc

cells = {
    "bcc": glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]),
}
data = {}
for name,cell in cells.items():
    cell.add_site([0,0,0])
    for z in (0,.5,1,1.5,2):  # sufficient to separate the even powers of J∥
        m = glc.model(cell,spin=.5)
        m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,-2*z]])
        c = glc.frequency_moments(m,order=8)
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        data[f"{name},{z}"] = r["frequency_moments"]["covariance"]  # all displacements

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
