import json, glc
outputs = {}
"""Leg and rung defects in a spin ladder. Separate periodic copies with longer cells."""

data = []
# Number of modified rungs, rung shift, shift on a single leg bond.
defects = [(1,.375,0),(1,-.375,0),(2,.375,0),(2,-.375,0),(2,.0625,0),
           (0,0,.75),(0,0,-.125)]
for n in (16,24):
    cell = glc.unit_cell([1,0,0],[0,1,0],dimension=1)
    rungs = [[cell.add_site([i/n,y,0]) for y in (0,.25)] for i in range(n)]
    for count,change,leg in defects:
        m = glc.model(cell,spin=0.5)
        strong = {}
        for i,(a,b) in enumerate(rungs):
            # Expand the change of the selected rungs together with the leg exchange.
            term = m.add_exchange(a,b,[0],1+change*(i<count))
            strong[term] = 1
            x,y = rungs[(i+1)%n]
            m.add_exchange(a,x,[int(i==n-1)],.125+leg*(i==0))
            m.add_exchange(b,y,[int(i==n-1)],.125)
        calc = glc.local_product(m,blocks=rungs,reference_exchanges=strong,order=1)
        calc.add_excitations()
        r = calc.run(threads=1)
        data.append([n,count,change,leg,r.band_branches([[0],[.5]])])

outputs["base"] = data

"""Local first-order terms of the random ladder Hamiltonian, J_R=1."""
import glc, json

data = []
for delta in (0, -.1):
    m = glc.model()
    a, b = m.add_spin(.5, [0]), m.add_spin(.5, [.5])
    rung = m.add_exchange(a, b, [0], 1+delta)
    for site in (a, b):
        m.add_exchange(site, site, [1], .1)
    calc = glc.local_product(m, blocks=[[a,b]], reference_exchanges={rung:1}, order=1)
    calc.add_excitations()
    data.append(calc.run(threads=1).band_branches([[0], [.25], [.5]]))

outputs["disorder"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
