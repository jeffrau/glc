"""Bilayer square antiferromagnet, Figs. 5 and 6. Energy per spin and one corner."""
import json
import glc

cell = glc.unit_cell([1,0], [0,1])
a = cell.add_site([0,0])
b = cell.add_site([0,0])
m = glc.model(cell, spin=.5)
m.add_exchange(a,b,[0,0],2.522)
for layer in (a,b):
    for shift in ([1,0], [0,1]):
        m.add_exchange(layer,layer,shift,1)

# O1=(nx+ny)/2 corresponds to GLC order nx+ny-2. O2 counts rungs.
out = {}
for name,ordering,n in [("average","arithmetic",4), ("area","area",9)]:
    calc = glc.nlce(m, expansion=glc.rectangles(ordering=ordering),
                    order=n, ground_state=True)
    out[name] = calc.run(threads=1).to_dict()
    cuts = [([1,0], .5), ([0,1], .5)]
    corner = glc.renyi_entropy(calc, planes=cuts, indices=[1, 1.125, 1.25, 1.5, 2], threads=3)
    out["corner_" + name] = corner.to_dict()
with open("result.json","w") as f:
    json.dump(out,f)
