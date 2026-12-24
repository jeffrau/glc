import glc, json
import numpy as np

data = {}
for d in (2, 3):
    cell = glc.unit_cell(*np.eye(d).tolist())
    cell.add_site([0]*d)
    for u in (0, .1, .7, 1.3, 1.9, 2.5, 3.1, 5):
        # A connected exchange monomial of degree five has at most six sites.
        grid = []
        for width in (.11, .14):
            samples = []
            for j in width*np.cos(np.pi*(np.arange(20)+.5)/20):
                m = glc.model(cell, spin=.5, field=[2*u, 0, 0])
                m.add_exchange(glc.neighbours(cell), np.diag([0,0,-4*j]).tolist())
                c = glc.nlce(m, temperatures=[1], order=6)
                c.add_observable("z", glc.spin([0,0,2]))
                chi = c.run(threads=2).susceptibility("z").at_order(6)
                samples.append([float(j), float(np.ravel(chi)[0])/2])
            grid.append(samples)
        data[f"{d},{u}"] = grid
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
