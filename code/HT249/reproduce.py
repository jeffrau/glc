"""Free energy at fixed Boltzmann weights."""
import glc
import numpy as np
import json

# Unit rung exchange. Triplet and singlet, or doublet and quartet.
sites = {"rung":np.diag([-.75,0.,.75,-1.]),
         "mixed":np.diag([-1.5,-1.5,0.,0.,0.,0.])}

data = {}
for key, site in sites.items():
    d = range(len(site))
    eye = np.eye(len(d))
    op = {f"{i}{j}":np.outer(eye[i],eye[j]).tolist() for i in d for j in d}
    op["I"] = eye.tolist()
    n = 5 if key == "rung" else 3
    grids = []
    for size, width in [(14,.11),(18,.16)]:
        for j in width*np.polynomial.chebyshev.chebpts1(size):
            m = glc.model()
            s = m.add_local(site.tolist(), op)
            for a in d:
                for b in d:
                    m.add_product(s,f"{a}{b}",s,f"{b}{a}",[1],float(j))
            m.add_product(s,"I",s,"I",[1],-float(j))
            # n exchange insertions on a chain span at most n+1 cells.
            c = glc.nlce(m, expansion=glc.cells(), order=n+1, temperatures=[1.,2.])
            z = c.run(threads=2).log_partition(per="cell").values
            grids.append([size,width,float(j),z[-1]])
    data[key] = grids
with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
