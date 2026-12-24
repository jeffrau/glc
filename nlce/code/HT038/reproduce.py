import glc, json
from itertools import combinations
from math import exp

# Heat peak of a single tetrahedron from its three energies.
a, b = 2., 4.
for _ in range(60):
    y = (a+b)/2
    z = exp(-y)
    f = 1 + 12*(z**3+z**4)/(1+4*z**3+3*z**4) - 8*(z+z**4)/(3+4*z+z**4)
    if y*f < 2:
        a = y
    else:
        b = y
Tm = 1/(a+b)
with open("grid.json") as f:
    T = [x*Tm for x in json.load(f)]
cell = glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0], coordinates="fractional")
m = glc.model(cell)
r = [[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
s = [m.add_spin(.5, [x/2 for x in p]) for p in r]
bonds = []
for sign in [0,-1]:
    for i,j in combinations(range(4), 2):
        delta = [sign*(x-y) for x,y in zip(r[j],r[i])]
        bonds.append(m.add_exchange(s[i],s[j],delta,[[0,0,0],[0,0,0],[0,0,1]]).bond)
c = glc.nlce(m, order=5, temperatures=T, expansion=glc.simplices(4, bonds=bonds), arithmetic="double")
heat = c.run(threads=1).heat_capacity(per="site")
with open("result.json","w") as f:
    json.dump({n:heat.at_order(n) for n in range(1,6)}, f)
