"""Spin one with vacancies, two anisotropic exchanges and a single-ion term."""
import glc
import json
from math import sqrt

data = {}
for n in (3,4,6):
    # The first three states form a spin-one triplet. Extra states are inert.
    zero = [[0]*n for _ in range(n)]
    op = {k:[row[:] for row in zero] for k in "xyz"}
    for i in (0,1):
        op["x"][i][i+1] = op["x"][i+1][i] = 1/sqrt(2)
        op["y"][i][i+1],op["y"][i+1][i] = -1j/sqrt(2),1j/sqrt(2)
    op["z"][0][0],op["z"][2][2] = 1,-1
    # G, H, L, F of Sec. 3, with the nearest longitudinal exchange set to one.
    for g,h,t,f in [(1,0,0,0),(.5,0,0,1),(1,.5,.5,0),(.5,-1,.25,-.5),(0,.5,1,.5)]:
        m = glc.model()
        site = [row[:] for row in zero]
        site[0][0] = site[2][2] = -f  # −D(Sᶻ)²
        a = m.add_local(site,op)
        for k in "xyz":
            m.add_product(a,k,a,k,[1],-1 if k=="z" else -g)
            m.add_product(a,k,a,k,[2],-h if k=="z" else -t)
        c = glc.frequency_moments(m,order=4)
        for k in "xz":
            c.add_observable(k,glc.operator(a,k))
        r = c.run(threads=1)
        for i in range(5):
            for k in "xz":
                v = r.frequency_moments(k,momentum=[i/8],per="cell")
                data[f"{n},{g},{h},{t},{f},{i},{k}"] = v.real[::2]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
