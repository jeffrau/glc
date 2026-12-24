import json
import glc

x, y = ([1,0],.5), ([0,1],.5)
out = {}
# The bilayer cut passes between rungs and does not break them.
for name,d,n in [('XY', 0, 4), ('S1', 5.625, 5), ('gapped', 7, 5)]:
    cell = glc.unit_cell([1,0],[0,1])
    a = cell.add_site([0,0])
    if d == 0:
        b = cell.add_site([.125,.125])
        m = glc.model(cell, spin=.5)
        for layer in (a,b):
            for shift in ([1,0],[0,1]):
                m.add_exchange(layer,layer,shift,[[4,0,0],[0,4,0],[0,0,0]])
        m.add_exchange(a,b,[0,0],[[4*5.460,0,0],[0,4*5.460,0],[0,0,0]])
    else:
        m = glc.model(cell,spin=1)
        m.add_exchange(glc.neighbours(cell),1)
        m.set_onsite(a, [[d,0,0],[0,0,0],[0,0,d]])
    c = glc.nlce(m, expansion=glc.rectangles(ordering="arithmetic"),
                 order=n, ground_state=True,
                 # The XY ground-state solve uses complex vectors for convergence.
                 limits={"thermal_real_arithmetic":False} if d==0 else {})
    indices = [1,1.5] if d==7 else [1,1.5,2,3]
    r = glc.renyi_entropy(c, planes=[x,y], indices=indices, threads=1)
    out[name] = r.to_dict()

with open("result.json","w") as f:
    json.dump(out, f, allow_nan=False)
