import glc, json
from math import sqrt

data = {}
for name, axes in [("tri",([.5,sqrt(3)/2],[1,0])), ("fcc",([1,0,1],[0,1,1],[0,1,-1]))]:
    cell = glc.unit_cell(*axes)
    cell.add_site([0]*len(axes))
    m = glc.model(cell,spin=.5,field=[1,0,0])
    m.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-4]])
    data[name] = []
    for j in range(8):
        c = glc.high_field(m,order=7,algorithm="abstract_graphs", limits=dict(max_clusters=3000000))
        c.add_static_response(glc.spin([0,0,2]),wavevector=[j/14]+[0]*(len(axes)-1))
        data[name].append(c.run(threads=3).static_response().susceptibility.coefficients)
zero = data
import glc,json
import numpy as np
from math import sqrt, pi, cos, tan

data = {}
for name, axes in [("tri",([.5,sqrt(3)/2],[1,0])), ("fcc",([1,0,1],[0,1,1],[0,1,-1]))]:
    cell = glc.unit_cell(*axes)
    cell.add_site([0]*len(axes))
    data[name] = []
    for j in range(5):
        grid = []
        for width in (.025,.036):
            samples = []
            for t in width*np.cos(np.pi*(np.arange(15)+.5)/15):
                line = [float(t)]
                for field in (1,0):
                    m = glc.model(cell,spin=.5,field=[field,0,0])
                    m.add_exchange(glc.neighbours(cell),np.diag([0,0,-4*t]).tolist())
                    supercell,_ = glc.supercell(m,[8]+[1]*(len(axes)-1))
                    weights = [cos(pi*j*x/4) for x in range(8)]
                    betas = [2/tan(i*pi/180) for i in (60,50,40,30,20)] if field else [1]
                    c = glc.nlce(supercell,betas=betas,order=5,limits=dict(max_clusters=1500000))
                    c.add_observable("z",glc.spin([0,0,2],weights=weights))
                    line += list(c.run(threads=3).susceptibility("z").at_order(5))
                samples.append(line)
            grid.append(samples)
        data[name].append(grid)
data = [zero,data]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
