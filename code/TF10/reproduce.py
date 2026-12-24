"""High-field limit of the FCC susceptibility, spin one half."""
import glc
import json

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
m = glc.model(cell,spin=.5,field=[1,0,0])
m.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-4]])  # Pauli exchange
c = glc.ising(m,order=7,algorithm="sites",axes=[[1,0,0]],symmetry=True,
              limits=dict(max_clusters=2_000_000))  # Twelve neighbours enlarge the order-seven inventory.
c.add_static_response(glc.spin([0,0,2]))
data = c.run(threads=1).static_response().susceptibility.coefficients


import glc, json
import numpy as np

cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
cell.add_site([0,0,0])
grid = []
for width in (.020, .026):
    samples = []
    for j in width*np.cos(np.pi*(np.arange(21)+.5)/21):
        m = glc.model(cell,spin=.5,field=[1,0,0])
        m.add_exchange(glc.neighbours(cell), np.diag([0,0,-4*j]).tolist())
        c = glc.nlce(m,betas=[1,2,4,6],order=6)
        c.add_observable("z", glc.spin([0,0,2]))
        r = c.run(threads=4).susceptibility("z").at_order(6)
        samples.append([float(j)]+(np.ravel(r)/2).tolist())
    grid.append(samples)
with open("result.json","w") as f:
    json.dump([data,grid],f,allow_nan=False)
