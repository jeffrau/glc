"""Infinite-temperature XXZ moments with binary bond occupations."""
import json
import glc
import numpy as np

data = {}
for lat, vectors in {"line":[[1]], "square":[[1,0],[0,1]], "sc":np.eye(3).tolist(),
                     "bcc":[[-1,1,1],[1,-1,1],[1,1,-1]], "fcc":[[0,1,1],[1,0,1],[1,1,0]]}.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    links = [list(b.shift) for b in glc.neighbours(cell)]
    for mode in ("a","b"):
        for g,h,l in [(1,0,0),(.5,0,0),(2,0,0),(.5,-1,.25)]:
            if h and mode=="b" and lat in ("sc","fcc"):
                continue
            bonds = links + ([list(b.shift) for b in glc.neighbours(cell,shell=2)] if h else [])
            sixth = mode=="a" and g==1 and lat in ("line","square")
            for occupied in ([1,0] if sixth else [1]):
                # At fourth order at most two distinct bonds meet at a site. Distinct
                # parity masks make their labels pairwise independent. In model b,
                # opposite endpoints carry the planar and axial flags of each bond.
                masks = len(bonds)*(1 if mode=="a" else 2)*occupied
                n = 1 << masks.bit_length()
                matrices = {"x":[[0,.5],[.5,0]], "y":[[0,-.5j],[.5j,0]], "z":[[.5,0],[0,-.5]]}
                op = {k:np.kron(np.eye(n),s).tolist() for k,s in matrices.items()}
                model = glc.model(glc.unit_cell(*vectors))
                terms = []
                for j,shift in enumerate(bonds):
                    for k,s in matrices.items():
                        bit = (1+j+(len(bonds) if mode=="b" and k=="z" else 0))*occupied
                        key = k+str(bit)
                        flags = [1 if not bit else (i & bit).bit_count()%2 for i in range(n)]
                        op[key] = np.kron(np.diag(flags),s).tolist()
                        x,z = (l,h) if j>=len(links) else (g,1)
                        terms.append((k,key,shift,-2*(z if k=="z" else x)))
                a = model.add_local(np.zeros((2*n,2*n)).tolist(),op,[0]*len(vectors))
                for k,key,shift,v in terms:
                    left,right = (k,key) if mode=="b" and k=="z" else (key,k)
                    model.add_product(a,left,a,right,shift,v)
                calc = glc.frequency_moments(model,order=6 if sixth else 4)
                calc.add_observable({k:glc.operator(a,k) for k in "xz"})
                r = calc.run(threads=1)
                if sixth:
                    data[f"{len(vectors)},{occupied}"] = [v for v in r["frequency_moments"]["covariance"] if v["a"]==v["b"]==1]
                if occupied:
                    for j in range(1,5):
                        for k in "xz":
                            v = r.frequency_moments(k,momentum=[j/8]+[0]*(len(vectors)-1),per="cell")
                            data[f"{lat},{mode},{g},{h},{l},{j},{k}"] = v.real[::2]
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
