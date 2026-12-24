"""Vacancy states give exact independent site dilution in the infinite-temperature trace."""
import glc
import json

data = {}
for n in (2,3,4):  # two magnetic states and n−2 inert ones, concentration c = 2/n
    zero = [[0]*n for _ in range(n)]
    op = {k:[row[:] for row in zero] for k in "xyz"}
    op["x"][0][1] = op["x"][1][0] = .5
    op["y"][0][1],op["y"][1][0] = -.5j,.5j
    op["z"][0][0],op["z"][1][1] = .5,-.5
    for lat in ("line","line+.5","line-.5","line+1","fcc"):
        if lat=="fcc":
            cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
            m = glc.model(cell)
            a = m.add_local(zero,op,[0,0,0])
            for k in op:
                m.add_product(glc.neighbours(cell),k,k,-2)
        else:
            m = glc.model()
            a = m.add_local(zero,op)
            for k in op:
                m.add_product(a,k,a,k,[1],-2)
                if lat!="line":
                    m.add_product(a,k,a,k,[2],-2*float(lat[4:]))
        c = glc.frequency_moments(m,order=6)
        c.add_observable("z",glc.operator(a,"z"))
        r = c.run(threads=1)
        data[f"{n},{lat}"] = r["frequency_moments"]["covariance"]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
