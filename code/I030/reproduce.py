"""Appendix. Projected imaginary-time moments on open square-lattice clusters."""
from itertools import permutations
import json
import numpy as np
import glc

# Connected site sets per lattice translation. Group equal bond graphs.
shapes = {((0,0),)}
graphs = {}
for n in range(1,7):
    for sites in shapes:
        edges = [(i,j) for i,(x,y) in enumerate(sites) for j,(u,v) in enumerate(sites)
                 if i<j and abs(x-u)+abs(y-v)==1]
        key = min(tuple(sorted(tuple(sorted((p[i],p[j]))) for i,j in edges))
                  for p in permutations(range(n)))
        graphs[key] = graphs.get(key,0)+1
    grown = [set(s)|{(x+i,y+j)} for s in shapes for x,y in s
             for i,j in [(1,0),(-1,0),(0,1),(0,-1)]]
    shapes = {tuple(sorted((x-min(s)[0],y-min(s)[1]) for x,y in s)) for s in grown if len(s)>n}

data = []
for edges,count in graphs.items():
    n = 1+max((j for i,j in edges),default=0)
    states = np.arange(2**n)
    flips = [int(i).bit_count() for i in states]
    # P projects onto all up, U onto the unnormalized sum of single flips.
    eye = np.eye(2**n)
    uniform = eye[[1<<i for i in range(n)]].sum(axis=0)
    ops = {"U":np.outer(uniform,uniform)}
    for i in states[::1]:
        if flips[i]%2==0:
            q = np.outer(eye[0],eye[i])
            ops[str(i)] = (q+q.T)/2
    for x in [0.5,1,1.5,-0.75]:
        h = np.zeros_like(eye)
        for i,j in edges:
            aligned = states[((states>>i)&1)==((states>>j)&1)]
            h[states,states] += .25
            h[aligned,aligned] -= .5
            h[aligned,aligned^(1<<i)^(1<<j)] -= x/2
        model = glc.model()
        a = model.add_local(h.tolist(),{k:v.tolist() for k,v in ops.items()})
        calc = glc.high_temperature(model,order=7,arithmetic="quad")
        calc.add_expectation({k:glc.operator(a,k) for k in ops})
        r = calc.run(threads=1)
        amplitudes = {k:r.expectation(k,per="cell").coefficients for k in ops}
        data.append([n,edges,count,x,r.energy_per_cell.coefficients,amplitudes])
json.dump(data,open("result.json","w"),allow_nan=False)
