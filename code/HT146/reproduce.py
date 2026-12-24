"""[111] moments with both nearest and next-nearest exchange."""
import glc
import json

data = {}
for lat in ("sc","fcc"):
    for g in (0,.4,.8,2):
        if lat=="sc":
            cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
        else:
            cell = glc.unit_cell([0,.5,.5],[.5,0,.5],[.5,.5,0])
        cell.add_site([0,0,0])
        m = glc.model(cell,spin=.5)
        m.add_exchange(glc.neighbours(cell),-1)
        m.add_exchange(glc.neighbours(cell,shell=2),-g)
        c = glc.frequency_moments(m,order=6)
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        for h in (.05,.125,.25,.375,.5):
            v = r.frequency_moments("z",momentum=[h,h,h])
            data[f"{lat},{g},{h}"] = v.real[::2]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
