"""Longitudinal spin-half susceptibilities in one, two and three dimensions."""
import glc
import json

data = {}
axes = [[1,0,0],[0,1,0],[0,0,1]]
for d in (1,2,3):
    cell = glc.unit_cell(*axes, dimension=d)
    cell.add_site([0,0,0])
    # Multiply both exchanges by three to keep b/a = 0, 1/3, 2/3, 1 exact.
    for a,b in [(3,0),(3,1),(3,2),(3,3),(0,3)]:
        m = glc.model(cell,spin=.5)
        m.add_exchange(glc.neighbours(cell),[[-2*b,0,0],[0,-2*b,0],[0,0,-2*a]])
        # Two field insertions leave seven exchange powers.
        c = glc.high_temperature(m,order=9,symmetry=True,arithmetic="rational")
        c.add_observable("z",glc.spin([0,0,2]))
        r = c.run(threads=1)
        data[f"{d},{a},{b}"] = r.susceptibility("z").coefficients_text

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
