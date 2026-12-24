"""Simple cubic spin ½. Sixth moments at infinite temperature, J₀ = 2."""
from itertools import combinations, product
import json
import glc
import numpy as np

cell = glc.unit_cell(*np.eye(3).tolist())
cell.add_site([0,0,0])
steps = {tuple(s*t for t in b.shift) for b in glc.neighbours(cell) for s in (-1,1)}
# A Pauli commutator grows or shrinks the support by one spin.
# Six steps from one spin back to one spin can visit at most four sites.
origin = (0,0,0)
clusters = {(origin,)}
data = {}
for n in range(2,5):
    clusters = {(origin,*sorted(set(c[1:]) | {u})) for c in clusters for v in c for d in steps
                if (u := tuple(a+b for a,b in zip(v,d))) not in c}
    for sites in sorted(clusters):
        edges = [(i,j) for i,j in combinations(range(n),2)
                 if tuple(a-b for a,b in zip(sites[i],sites[j])) in steps]
        key = json.dumps(edges)
        if key not in data:
            data[key] = {"sites":[], "moments":{}}
        data[key]["sites"].append(sites)
        # Independent on/off switches for transverse and axial exchange on each bond.
        for mask in range(1,4**len(edges)):
            if str(mask) in data[key]["moments"]:
                continue
            values = []
            for g in range(-3,5):
                model = glc.model()
                spins = [model.add_spin(.5) for _ in sites]
                for b,(i,j) in enumerate(edges):
                    xy,z = (mask >> (2*b)) & 1, (mask >> (2*b+1)) & 1
                    if xy or z:
                        model.add_exchange(spins[i],spins[j],[0],np.diag([-2*g*xy,-2*g*xy,-2*z]).tolist())
                calc = glc.frequency_moments(model, order=6)
                calc.add_observable({k:glc.spin(k) for k in "xz"})
                r = calc.run()
                values.append([[r.frequency_correlation((k,spins[0]),(k,s))[6].real
                                for k in "xz"] for s in spins])
            data[key]["moments"][str(mask)] = values
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
