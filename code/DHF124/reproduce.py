"""Biquadratic ladder, Eqs. (2)–(4). Expand the ring exchange in spin products."""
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
for leg,ring in [(1,-1),(1,0),(1,.5),(1,1),(0,1)]:
    m = glc.model()
    # The two neighboring squares together add one J_ring to the rung exchange.
    r = m.add_local(op["rung"],op,v=[[ring*t for t in row] for row in op["rung"]])
    m.add_product(r,"rung",r,"rung",[1],2*ring)
    for a in "xyz":
        for u in (a+"i","i"+a):
            m.add_product(r,u,r,u,[1],leg+ring/2)
            m.add_product(r,u,r,u[::-1],[1],ring/2)  # diagonals
        for b in "xyz":
            m.add_product(r,a+b,r,a+b,[1],2*ring)
            m.add_product(r,a+b,r,b+a,[1],-2*ring)
    calc = glc.local_product(m,order=6 if leg==ring else 3)  # Extra powers on the exact line.
    calc.add_excitations()
    run = calc.run(threads=1)
    data.append([leg,ring,run.to_dict()["hopping"]])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
