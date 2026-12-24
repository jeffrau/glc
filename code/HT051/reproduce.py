"""Nearest vortex–antivortex pair density, Betts et al., Eq. (7)."""
import glc
import json
from math import sqrt

m = glc.model(glc.unit_cell([1,0],[.5,sqrt(3)/2]))
s = m.add_spin(.5,[0,0])
for d in ([1,0],[0,1],[-1,1]):
    m.add_exchange(s,s,d,[[-2,0,0],[0,-2,0],[0,0,0]])
# Sites (3,2) and (4,1) are parallel bonds in Fig. 2.
b = m.cell.bond(s,s,[1,0])
xx = glc.bond_operator([b],[[4,0,0],[0,0,0],[0,0,0]])
xy = glc.bond_operator([b],[[0,4,0],[0,0,0],[0,0,0]])
yx = glc.bond_operator([b],[[0,0,0],[4,0,0],[0,0,0]])
# Allow translated pairs and triangular graphs above the default 100,000.
c = glc.high_temperature(m,order=6,symmetry=True,limits=dict(max_clusters=4_000_000))
p = {"x":glc.spin([2,0,0]),"xx":xx,"xy":xy,"yx":yx}
pairs = [(0,0,[1,0]),(0,0,[-2,1]),(1,1,[-1,1]),(2,3,[-1,1])]
c.add_static_structure_factor(p,pairs=[dict(a=i,b=j,delta=d) for i,j,d in pairs])
r = c.run(threads=2)
v = [[z.real for z in r.correlation(i,j,d)] for i,j,d in pairs]
# One derivative of the triangular-lattice free energy gives the vortex density.
c = glc.high_temperature(m, order=13, symmetry=True, arithmetic="rational",
                         limits=dict(max_clusters=40_000_000))
with open("result.json","w") as f:
    json.dump(dict(correlations=v, logZ=c.run(threads=12).log_partition().coefficients_text), f)
