import glc,json,math

def cluster(tri, spin, j, K, n, bonds):
    m = glc.model(glc.unit_cell([1],coordinates="fractional"))
    degree = [0]*n
    for a,b,d in bonds:
        degree[a] += 1
        degree[b] += 1
    missing = [(6 if tri else 4)-v for v in degree]
    s = [m.add_spin(spin,[i/n],field=[0,0,K*v]) for i,v in enumerate(missing)]
    for a,b,d in bonds:
        z = (-1,1,-1)[d] * j * math.sqrt(3)/2
        J = [[-j/2,0,-z],[0,j,0],[z,0,-.5]] if tri else [[-j,0,0],[0,j,0],[0,0,-1]]
        m.add_exchange(s[a],s[b],[0],J)
    c = glc.nlce(m,expansion=glc.cells(),order=1,ground_state=True)
    c.add_expectation("Sz",glc.spin("z"))
    r = c.run(threads=1)
    return [r.energy_per_cell.at_order(1)[0]+spin*K*sum(missing),
            r.expectation("Sz",per="cell").at_order(1)[0]]

with open("requests.json") as f:
    magnetic = [cluster(*q) for q in json.load(f)]

import numpy as np

# Spin-one trimer. The total spins 0,1,2,3 have energies -3,-2,0,3.
I = np.eye(3)
z = np.diag([1., 0., -1.])
p = np.sqrt(2.) * np.diag([1., 1.], 1)
ops = {"z": z, "p": p, "m": p.T}
pair = np.kron(z,z) + (np.kron(p,p.T) + np.kron(p.T,p))/2
H = np.kron(pair,I) + np.kron(I,pair)
for a,b in [(z,z),(p/2,p.T),(p.T/2,p)]:
    H += np.kron(np.kron(a,I),b)
unit = np.eye(27)
singlet = -(H+2*unit) @ H @ (H-3*unit) / 18
site = {k:np.kron(a,np.eye(9)).tolist() for k,a in ops.items()}

def energy(J, field):
    m = glc.model(glc.unit_cell([1], coordinates="fractional"))
    # The two trimers share one bond. Each has five exterior bonds.
    h = (H - 5*field*singlet).tolist()
    a,b = [m.add_local(h, site, [x]) for x in (0, .5)]
    for u,v,w in [("z","z",1),("p","m",.5),("m","p",.5)]:
        m.add_product(a,u,b,v,[0],w*J)
    c = glc.nlce(m, order=1, expansion=glc.cells(), ground_state=True)
    return c.run(threads=1).energy_per_cell.at_order(1)[0]

grid = [(.82,k/100) for k in range(51)] + [(j/20,.05) for j in range(21)]
data = [[j,k,energy(j,k),energy(j,6*k)] for j,k in grid]
with open("result.json","w") as f:
    json.dump([magnetic,data],f,allow_nan=False)
