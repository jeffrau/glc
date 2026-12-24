import json, glc
outputs = {}

from math import sqrt

# Use one vertical dimer per triangular cell. Retain the hoppings for both gap momenta.
data = {}
cell = glc.unit_cell([1, 0, 0], [-0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0, -0.25], [0, 0, 0.25]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
limits = dict(worker_batch_size=4096, max_local_workspace_bytes=16 * 1024**3, max_clusters=60_000_000)
calc = glc.local_product(model, order=9, blocks=[[a, b]], block_origins=[[0, 0]], symmetry=True, limits=limits)
calc.add_excitations()
data['dhf091_gap'] = calc.run(threads=16).to_dict()

outputs["base"] = data

cell = glc.unit_cell([1, 0, 0], [-0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0, -0.25], [0, 0, 0.25]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
limits = dict(worker_batch_size=4096, max_local_workspace_bytes=16 * 1024**3, max_clusters=60_000_000)
calc=glc.local_product(model,order=9,blocks=[[a,b]],symmetry=True,limits=limits)
calc.add_static_response(glc.spin('z',weights=[1,-1]),wavevector=[0, 0])
r=calc.run(threads=9)
outputs["zero"] = r.to_dict()

cell=glc.unit_cell([1.5,-sqrt(3)/2,0],[0,sqrt(3),0],[0,0,3], dimension=2, coordinates='cartesian')
blocks=[[cell.add_site([i,0,z]) for z in (0,1)] for i in range(3)]
model=glc.model(cell,spin=.5)
for i,(a,b) in enumerate(blocks):
    model.add_exchange(a,b,[0,0],1)
    for x,y in [(1,0),(0,1),(1,1)]:
        j=(i+x+y)%3
        v=(i+x+y-j)//3
        for k in range(2):
            model.add_exchange(blocks[i][k],blocks[j][k],[i+x-j-v,v],1)
calc=glc.local_product(model,order=7,blocks=blocks,symmetry=True,limits=dict(max_clusters=5000000))
calc.add_static_response(glc.spin('z',weights=[1,-1,-.5,.5,-.5,.5]),wavevector=[0,0])
r=calc.run(threads=6)
outputs["af"] = r.to_dict()

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
