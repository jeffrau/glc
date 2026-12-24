"""Spin-½ XXZ moments with independent bond dilution."""
import glc
import json

data = {}
n = 8
zero = [[0]*n for _ in range(n)]
op = {k:[row[:] for row in zero] for k in "xyz"}
# Each pair of states is a spin doublet at fixed bond occupations.
for i in range(0,n,2):
    op["x"][i][i+1] = op["x"][i+1][i] = .5
    op["y"][i][i+1],op["y"][i+1][i] = -.5j,.5j
    op["z"][i][i],op["z"][i+1][i+1] = .5,-.5
# Two independent binary variables, each carried once on the left site.
for d in range(2):
    for k in "xyz":
        op[k+str(d)] = [r if (i>>(1+d))&1 else [0]*n for i,r in enumerate(op[k])]
for mode in ("shared","independent"):
    for h in (0,.5,1,2,-1):
        m = glc.model()
        a = m.add_local(zero,op)
        for k in "xyz":
            bit = 1 if mode=="independent" and k=="z" else 0
            m.add_product(a,k+str(bit),a,k,[1],-2*h if k=="z" else -2)
        c = glc.frequency_moments(m,order=4)
        for k in "xz":
            c.add_observable(k,glc.operator(a,k))
        r = c.run(threads=1)
        for i in range(3):
            for k in "xz":
                v = r.frequency_moments(k,momentum=[i/4],per="cell")
                data[f"{mode},{h},{i},{k}"] = v.real[::2]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
