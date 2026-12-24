import json
import glc

x, y = ([1,0],.5), ([0,1],.5)
out = {}
# Square Heisenberg bilayer at criticality.
cell = glc.unit_cell([1,0], [0,1])
a = cell.add_site([0,0])
b = cell.add_site([.125,.125])
m = glc.model(cell, spin=.5)
m.add_exchange(a,b,[0,0],2.522)
for layer in (a,b):
    for shift in ([1,0], [0,1]):
        m.add_exchange(layer,layer,shift,1)
# Mean side (n+2)/2 for the arithmetic scheme and n rungs for area.
for ordering,n in [("arithmetic",4),("area",10)]:
    c = glc.nlce(m, expansion=glc.rectangles(ordering=ordering),
                 order=n, ground_state=True)
    r = glc.renyi_entropy(c, planes=[x,y], indices=[1,1.125,1.25,1.5,2], threads=1)
    out[ordering] = r.to_dict()

with open("result.json","w") as f:
    json.dump(out, f, allow_nan=False)
