"""Cyclic exchange, Eq. (1). Use a four-state rung as the local Hilbert space."""
from itertools import product
import json
import glc

x = [[0,.5],[.5,0]]
y = [[0,-.5j],[.5j,0]]
z = [[.5,0],[0,-.5]]
ops = dict(zip("ixyz", ([[1,0],[0,1]],x,y,z)))
states = list(product(range(2), repeat=2))
op = {a+b:[[u[i][k]*v[j][l] for k,l in states] for i,j in states]
      for a,u in ops.items() for b,v in ops.items()}
op["rung"] = [[sum(op[a+a][i][j] for a in "xyz") for j in range(4)] for i in range(4)]

data = []
# A triangular grid spans degree six. Keep two positive couplings for independent checks.
grid = [((i-2)/2,(j-2)/2) for i in range(7) for j in range(7-i)]
for leg,ring in grid+[(.8,.15),(.2,.2)]:
    m = glc.model()
    r = m.add_local(op["rung"],op,physical_spins=2)
    m.add_product(r,"rung",r,"rung",[1],2*ring)
    for a in "xyz":
        for u in (a+"i","i"+a):
            m.add_product(r,u,r,u,[1],leg)
        for b in "xyz":
            m.add_product(r,a+b,r,a+b,[1],2*ring)   # parallel edges
            m.add_product(r,a+b,r,b+a,[1],-2*ring)  # diagonals
    calc = glc.high_temperature(m, order=6)  # Two powers for the field derivative of log Z.
    calc.add_observable("M",glc.components([glc.operator(r,"zi"), glc.operator(r,"iz")]))
    run = calc.run(threads=2)
    data.append([leg,ring,run.log_partition(per="site").coefficients,
                 run.susceptibility("M").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
