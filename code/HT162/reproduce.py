"""Eq. (1) for the mixed-spin paramagnet at infinite temperature.
Each site stays in one block, with probabilities 2/5 and 3/5 in the trace.
"""
import glc
import json
from math import sqrt

zero = [[0]*5 for _ in range(5)]
op = {k:[row[:] for row in zero] for k in ("Ax","Ay","Az","Bx","By","Bz")}
for species,i,s in [("A",0,.5),("B",2,1)]:
    for j in range(int(2*s)+1):
        op[species+"z"][i+j][i+j] = s-j
        if j:
            t = sqrt(j*(2*s+1-j))/2  # spin ladder matrix element divided by two
            a,b = i+j-1,i+j
            op[species+"x"][a][b] = op[species+"x"][b][a] = t
            op[species+"y"][a][b],op[species+"y"][b][a] = -1j*t,1j*t

# Each pair gives (I_0, I_+) for AA, AB and BB, respectively.
data = {"literal": {}, "without_half": {}}
for lat in ("sc","fcc"):
    for label,pairs in [("iso",[(1,1)]*3),("mixed",[(1,.5),(-.5,1),(.5,-1)]),
                        ("decoupled",[(1,1),(0,0),(1,1)]),("easy",[(.5,1),(1,.5),(-1,1)]),
                        ("planar",[(0,1),(.5,.5),(1,0)])]:
        # Eq. (1) divides the AB Cartesian transverse term by two.
        # The second calculation tests its omission as a diagnostic.
        for reading, factor in [("literal", .5), ("without_half", 1)]:
            if lat=="sc":
                cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
            else:
                cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
            m = glc.model(cell)
            a = m.add_local(zero,op,[0,0,0])
            bonds = glc.neighbours(cell)
            for ab,(z,x) in zip(("AA","AB","BB"),pairs):
                if ab == "AB":
                    x *= factor
                for left,right in sorted(set([ab,ab[::-1]])):  # both species orders
                    for k in "xyz":
                        m.add_product(bonds,left+k,right+k,-2*z if k=="z" else -2*x)
            c = glc.frequency_moments(m,order=4)
            for k in ("Az","Bz","Ax","Bx"):
                c.add_observable(k,glc.operator(a,k))
            r = c.run(threads=1)
            data[reading][f"{lat},{label}"] = r["frequency_moments"]["covariance"]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
