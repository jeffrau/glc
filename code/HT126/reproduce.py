"""Independent x,y,z switches on each bond of a dimer, path and triangle."""
import json
from itertools import product
import numpy as np
import glc

def average(s, J, c, bonds):
    size = min(bonds+1, 3)
    order = 4 if bonds==3 else 6
    mean = np.zeros((size, size, order//2), dtype=np.longdouble)
    c = np.asarray(c, dtype=np.longdouble)
    for flags in product([0,1], repeat=3*bonds):
        on = np.array(flags).reshape(bonds,3)
        probability = np.prod(np.where(on, c, 1-np.array(c)))
        if not probability or not on.any():
            continue  # the empty graph has zero positive moments
        m = glc.model()
        sites = [m.add_spin(s) for _ in range(size)]
        for i, mask in enumerate(on):
            if mask.any():
                m.add_exchange(sites[i], sites[(i+1)%size], [0], np.diag(-mask*J).tolist())
        calc = glc.frequency_moments(m, order=order)
        for i, weights in enumerate(np.eye(len(sites))):
            calc.add_observable(str(i), glc.spin("z", weights=weights.tolist()))
        r = calc.run(threads=1)
        # The switches are fixed for the entire moment, then averaged.
        for i,j in np.ndindex(mean.shape[:2]):
            mean[i,j] += probability*np.asarray(r.frequency_correlation(str(i),str(j),[0]).real[2::2], dtype=np.longdouble)
    return mean

data = {}
for s,x,y,z in product((.5,1,1.5),(1,2),(1,3),(1,2)):
    for c in [(1,1,1), (.5,2/3,1/3)]:
        dimer = average(s, [x,y,z], c, 1)
        path = average(s, [x,y,z], c, 2)
        path[:2,:2] -= dimer  # remove both single-bond embeddings
        path[1:,1:] -= dimer
        triangle = average(s, [x,y,z], c, 3)
        # Each edge and each two-edge path occurs three times in a triangle.
        for i in range(3):
            edge = np.ix_([i,(i+1)%3], [i,(i+1)%3])
            triangle[edge] -= dimer[:,:,:2]
            triangle -= np.roll(path[:,:,:2], (i,i), axis=(0,1))
        data[','.join(map(str,(s,x,y,z,*c)))] = [a.astype(float).tolist() for a in (dimer, path, triangle)]
with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
