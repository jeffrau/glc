"""Infinite-temperature moments for independently diluted cubic magnets."""
import glc
import json

data = {}
for n in (2,3,4):
    zero = [[0]*n for _ in range(n)]
    op = {k:[row[:] for row in zero] for k in "xyz"}
    # Only the first two states are magnetic. The rest are inert.
    i = 0
    op["x"][i][i+1] = op["x"][i+1][i] = .5
    op["y"][i][i+1],op["y"][i+1][i] = -.5j,.5j
    op["z"][i][i],op["z"][i+1][i+1] = .5,-.5
    for lat in ("sc","bcc","fcc"):
        if lat=="sc":
            cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
        if lat=="bcc":
            cell = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
        if lat=="fcc":
            cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
        if n==2:
            clean = glc.model(glc.unit_cell(*cell.lattice))
            b = clean.add_spin(.5,[0,0,0])
            clean.add_exchange(glc.neighbours(clean.cell),-2)
            # The double commutator relates the clean second moment to the energy.
            thermal = glc.high_temperature(clean,order=5).run(threads=1)
            data[lat] = thermal.energy.coefficients
        m = glc.model(cell)
        a = m.add_local(zero,op,[0,0,0])
        bonds = glc.neighbours(cell)
        for k in "xyz":
            m.add_product(bonds,k,k,-2)
        c = glc.frequency_moments(m,order=4)
        c.add_observable("z",glc.operator(a,"z"))
        r = c.run(threads=1)
        for i in (1,2):
            v = r.frequency_moments("z",momentum=[i/4,0,0],per="cell")
            data[f"{n},{lat},{i}"] = v.real[::2]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
