"""Ising expansion of the open-chain vacuum vector in Appendix B."""
import glc
import json
import numpy as np

def flips(x):
    # Bits denote deviations from the Néel state. Q flips an antiparallel pair.
    for j in range(length-1):
        if (x>>j)&3 in (0,3):
            yield x^(3<<j)

data = {}
for length in (10,12):
    # Every state through third order is at graph distance at most three.
    states = {0}
    for step in range(3):
        states |= {y for x in states for y in flips(x)}
    index = {x:j for j,x in enumerate(sorted(states))}
    size = len(states)
    H0 = np.zeros((size,size))
    V = np.zeros_like(H0)
    for x,i in index.items():
        # Add one frozen Néel neighbour at the far end.
        H0[i,i] = (x^(x>>1)).bit_count()
        for y in flips(x):
            if y in states:
                V[index[y],i] = -2
    for walls in [(),(2,),(3,1),(4,2),(5,3),(4,),(5,1),(5,3,2),(6,4,3,1),
                  (6,),(7,1),(4,3,1),(7,3,2),(7,5,4),(5,4,2,1),
                  (8,6,5,1),(8,4,3,1),(8,6,5,3,2),(9,7,6,4,3,1)]:
        x = 0
        for wall in walls:
            x ^= (1<<wall)-1
        operator = np.zeros_like(V)
        j = index[x]
        operator[j,0] = operator[0,j] = 1 if j==0 else .5
        chain = glc.model()
        a = chain.add_local(H0.tolist(), {"amplitude":operator.tolist()}, v=V.tolist())
        calc = glc.local_product(chain,order=3)
        calc.add_observable("path",glc.operator(a,"amplitude"))
        data[f"{length}:" + ",".join(map(str,walls))] = calc.run(threads=1).expectation("path",per="cell").coefficients
with open("result.json","w") as stream:
    json.dump(data,stream)
