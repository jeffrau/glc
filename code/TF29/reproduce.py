import json
import glc
import numpy as np
from math import sqrt

data = {}
# A triangular or square Ising model of the active stabilizers.
for name, second, field, exchange, order in [("z",[0,1],1,-4,8)]:
    cell = glc.unit_cell([1,0],second)
    cell.add_site([0,0])
    m = glc.model(cell, spin=.5, field=[0,0,field])
    m.add_exchange(glc.neighbours(cell),[[exchange,0,0],[0,0,0],[0,0,0]])
    c = glc.ising(m, axes=[[0,0,1]], order=order, algorithm="sites",
                  symmetry=True, arithmetic="rational")
    if name != "y":
        c.add_excitations()
    r = c.run(threads=1)
    data[name] = {"energy": r.energy_per_cell.coefficients_text}
    if name != "y":
        data[name]["gap"] = r.band_series([0,0]).coefficients_text
# Diagonal cylinders identify (x,y) and (x+w,y-w).
# Each slice x+y contains the two outgoing links of every vertex.
for w,n,kind in [(3, 5, 'energy'), (3, 4, 'gap')]:
    size = 2*w
    basis = np.arange(1<<size)
    z = np.diag([1.,-1.])
    x = np.array([[0.,1.],[1.,0.]])
    operators = {}
    for i in range(w):
        for label,axes in [("outX",[2*i,2*i+1]), ("inX",[2*((i-1)%w),2*i+1]),
                           ("outZ",[2*i,2*i+1]), ("inZ",[2*i,2*((i+1)%w)+1])]:
            # Resolve both Pauli components along the field and perpendicular to it.
            p = (z+x)/sqrt(2) if label.endswith("X") else (z-x)/sqrt(2)
            a = np.ones((1,1))
            for j in range(size):
                a = np.kron(a, p if j in axes else np.eye(2))
            operators[label+str(i)] = a
    h0 = np.diag([int(j).bit_count()-w for j in basis])
    m = glc.model()
    site = m.add_local(h0, operators)
    for i in range(w):
        m.add_product(site,"inX"+str(i),site,"outX"+str(i),[1],-1)
        m.add_product(site,"outZ"+str(i),site,"inZ"+str(i),[1],-1)
    c = glc.local_product(m, order=n)
    if kind == "gap":
        c.add_excitations()
    r = c.run(threads=1)
    data[f"strong_{w}_{kind}"] = [r.energy_per_cell.coefficients]
    if kind == "gap":
        data[f"strong_{w}_{kind}"].append(r.branches([0]))
# A strip has w rows of stars and w-1 rows of plaquettes.
# A horizontal edge needs both adjacent plaquettes, so omit the boundary edges.
# Opposite strings anticommute exactly when the two components act on the same edge.
for w,n,ratios in [(3, 6, [0, 0.5, 1, 1.5, 2]), (4, 6, [0, 0.5, 1, 1.5, 2])]:
    dim = 1 << (2*w-1)
    def pauli(flip, phase=0):
        values = [(-1)**((j & phase).bit_count()) for j in range(dim)]
        return np.eye(dim)[np.arange(dim)^flip]*values
    stars = [1<<i for i in range(w)]
    faces = [1<<(w+i) for i in range(w-1)]
    h0 = np.diag([i.bit_count() for i in range(dim)])
    for t in ratios:
        v = np.zeros_like(h0, dtype=float)
        ops = {}
        for y in range(w-1):
            v -= pauli(stars[y]+stars[y+1])
            ops["L"+str(y)] = pauli(faces[y])
            ops["R"+str(y)] = pauli(faces[y],sum(stars[y+1:]))
        for y in range(1,w-1):
            v -= t*pauli(faces[y-1]+faces[y])
            ops["P"+str(y)] = pauli(stars[y],sum(faces[:y]))
            ops["Q"+str(y)] = pauli(stars[y])
        m = glc.model()
        a = m.add_local(h0, ops, v=v)
        for y in range(w-1):
            m.add_product(a, "L"+str(y), a, "R"+str(y), [1], -t)
        for y in range(1,w-1):
            m.add_product(a, "P"+str(y), a, "Q"+str(y), [1], -1)
        c = glc.local_product(m, order=n)
        r = c.run(threads=1)
        data[f"{w}_{t}"] = r.energy_per_cell.coefficients

with open("result.json","w") as f:
    json.dump(data, f, default=str, allow_nan=False)
