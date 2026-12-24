import json
import glc
import numpy as np

# Spin 1/2. A wall is a parallel bond. Group two neighbouring bonds.
x = np.array([[0,1],[1,0]])
p, eye = np.diag([1,0]), np.eye(2)
ops = {"left":np.kron(x,eye), "right":np.kron(eye,x),
       "left0":np.kron(x,p), "right0":np.kron(p,x)}
m = glc.model()
a = m.add_local(np.diag([0,.5,.5,1]).tolist(), {k:v.tolist() for k,v in ops.items()})
# Exchange across an antiparallel bond flips the two adjacent wall bits.
m.add_product(a,"left0",a,"left",[1],.5)
m.add_product(a,"right",a,"right0",[1],.5)
c = glc.local_product(m,order=12,wave_storage="sparse")
c.add_excitations(levels=[[1,2]])
r = c.run(threads=3)
hops = [[i,j,d[0],[z.real for z in s]] for (i,j,d),s in r.hopping.items()]
data = {"spinon": hops}
# Magnons in a two-site magnetic cell. Only spin one uses the staggered field.
cell = glc.unit_cell([1])
cell.add_site([0])
cell.add_site([.5])
for spin, sign, top, key in [(1,-1,10,"neel_chain_2"), (1.5,1,8,"neel_chain_3")]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), 1)
    c = glc.ising(model, axes=[[0,0,sign],[0,0,-sign]], order=top,
                  auxiliary_field=int(spin==1), algorithm="sites")
    c.add_excitations()
    h = c.run(threads=4).hopping
    data[key] = [[i,j,d[0],[z.real for z in s]] for (i,j,d),s in h.items()]
json.dump(data,open("result.json","w"),allow_nan=False)
