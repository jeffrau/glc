"""Competing ordered states of the frustrated spin-half FCC antiferromagnet."""
import glc
import json

data = {}
basis = [[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]]
for phase in ("AF1","AF3","planes","tetra"):
    if phase=="AF1":
        cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
        sites,signs = basis,[1,1,-1,-1]
    elif phase=="AF3":
        cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,2])
        sites = basis+[[x,y,z+1] for x,y,z in basis]
        signs = [1,1,-1,-1,-1,-1,1,1]
    else:
        # All second neighbours reverse spin. The two patterns differ within a tetrahedron.
        cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
        sites = basis+[[x+1,y,z] for x,y,z in basis]
        signs = [1,-1,-1,-1] if phase=="planes" else [1,1,1,1]
        signs = signs+[-s for s in signs]
    for p in sites:
        cell.add_site(p)
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),1)
    if phase in ("planes","tetra"):
        m.add_exchange(glc.neighbours(cell,2),.7)
    for t in ([0,1] if phase in ("planes","tetra") else [0,.5]):
        # t multiplies the auxiliary field that vanishes at full coupling.
        c = glc.ising(m,order=8 if phase.startswith("AF") else 6,axes=[[0,0,s] for s in signs],algorithm="sites",
                      symmetry=True,auxiliary_field=t,
                      limits=dict(max_clusters=12000000))  # Eighteen neighbours in AF2 raise the site count.
        data[f"{phase},{t}"] = c.run(threads=1).energy.coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
