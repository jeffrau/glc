"""Spin-½ XXZ moments with independent site dilution."""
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
        for h in (0,.5,1,2,-1):  # longitudinal relative to planar exchange
            if lat=="sc":
                cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
            if lat=="bcc":
                cell = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
            if lat=="fcc":
                cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
            m = glc.model(cell)
            a = m.add_local(zero,op,[0,0,0])
            bonds = glc.neighbours(cell)
            for k in "xyz":
                m.add_product(bonds,k,k,-2*h if k=="z" else -2)
            c = glc.frequency_moments(m,order=4)
            for k in "xz":
                c.add_observable(k,glc.operator(a,k))
            r = c.run(threads=1)
            # Uniform, quarter-period and half-period along a primitive axis.
            for i in range(3):
                for k in "xz":
                    v = r.frequency_moments(k,momentum=[i/4,0,0],per="cell")
                    data[f"{n},{lat},{h},{i},{k}"] = v.real[::2]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
