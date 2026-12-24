"""Alternating spin-half chain with frustration α and dimerization δ."""
import json
import glc

cell = glc.unit_cell([1,0,0], [0,2,0], [0,0,3], dimension=1, coordinates="fractional")
a,b = cell.add_site([0]), cell.add_site([.5])

def thermal(x, d, order, scale=1):
    m = glc.model(cell, spin=.5)
    m.add_exchange(a,b,[0],(1+d)/scale)
    m.add_exchange(b,a,[1],(1-d)/scale)
    if x:
        for s in (a,b):
            m.add_exchange(s,s,[1],x)
    calc = glc.high_temperature(m, order=order, symmetry=True,
                                limits=dict(max_clusters=5_000_000, kernel_cache_bytes=512*1024**2))
    if order > 10:
        calc.add_observable("spin",glc.spin("z"))
    return calc.run(threads=5)

# Translation reverses δ. Both grids span α^i δ^(2j) with i+2j ≤ 10.
data = dict(heat=[], response=[], chain=[])
alpha = [0,1,-1,.5,-.5,2,-2,.25,-.25,4,-4]
for j,d in enumerate([0,1,.5,2,.25,1.5]):
    for i,x in enumerate(alpha[:11-2*j]):
        r = thermal(x,d,17 if i==0 else 11 if i+2*j<10 else 10)
        data["heat"].append([x,d,r.heat_capacity().coefficients[:11]])
alpha = [0,1,-1,.5,-.5,.875,-.875,.25,-.25,.6875,-.6875]
samples = [(x,d) for j,d in enumerate([0,1.5,.875,1.25,.5,1.75]) for x in alpha[:11-2*j]]
for x,d in samples + [(.375,.625),(-.75,1.125)]:
    r = thermal(x,d,12)
    data["response"].append([x,d,r.susceptibility("spin").coefficients[1:]])

# In the unfrustrated limit, bound the exchanges using a power of two.
for d in [0,.1875,.375,.5625,.875,1.125,1.75,2.75,5.5,16]:
    scale = 1 if d<=1 else 2**int(d).bit_length()
    r = thermal(0,d,20,scale)
    data["chain"].append([d,scale,r.heat_capacity().coefficients[:19],
                          r.susceptibility("spin").coefficients[1:20]])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
