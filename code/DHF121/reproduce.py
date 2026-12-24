"""Spin ladder with cyclic exchange, Eqs. (1)–(2). One four-state space per rung."""
from itertools import product
import json
import glc

# |↑↑〉, |↑↓〉, |↓↑〉, |↓↓〉 on a rung. Each matrix sends |j〉 to |i〉.
states = range(4)
units = {f"{i}{j}":[[int(a==i and b==j) for b in states] for a in states]
         for i,j in product(states, repeat=2)}
rung = [[.25,0,0,0],[0,-.25,.5,0],[0,.5,-.25,0],[0,0,0,.25]]
data = []
for leg,ring in [(1,-1),(1,0),(1,.5),(1,1),(0,1), (.25,-.15),(.25,0),(.25,.15)]:
    model = glc.model()
    u = model.add_local(rung, units)
    for a,b,c,d in product(range(2), repeat=4):
        # Read each square clockwise from the upper left. S·S = swap/2 − 1/4.
        left,right = 2*a+d,2*b+c
        terms = [(leg,b,a,c,d), (leg,a,b,d,c), (-leg,a,b,c,d),
                 (ring,d,a,b,c), (ring,b,c,d,a)]
        for scale,w,x,y,z in terms:
            model.add_product(u, f"{2*w+z}{left}", u, f"{2*x+y}{right}", [1], scale/2)
    order = 9 if leg==.25 else 6 if leg==ring else 3  # Fig. 2 controls, dimer line, Eq. (7).
    calc = glc.local_product(model, order=order)
    calc.add_excitations()
    r = calc.run(threads=1)
    data.append([leg,ring,r.to_dict()["hopping"]])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
