import glc, json
with open("temperatures.json") as f:
    T = json.load(f)
cell = glc.unit_cell([1,1], [1,-1], coordinates="fractional")
m = glc.model(cell)
a, b = m.add_spin(.5,[0,0]), m.add_spin(.5,[.5,.5])
for d in ([0,0], [0,-1], [-1,0], [-1,-1]):
    m.add_exchange(a,b,d,1.)
square = [a, b.at([0,-1]), a.at([1,0]), b]
calc = glc.nlce(m, order=5, expansion=glc.units([square]), temperatures=T,
                arithmetic="double", dense_solver="auto", symmetry=True)
r = calc.run(threads=2)
print([[sum(b["count"] for b in o[k]) for k in ("mkl_blocks","dense_blocks")] for o in r.plan.orders])
data = {"square":[r.energy.at_order(n) for n in range(1,6)]}

# Zero-field Ising traces factorize at a shared spin.
import numpy as np
with open("elbows.json") as f:
    grids, graphs, weights = json.load(f)
for key,T in grids.items():
    finite = {}
    for case in (key,"omit"+key):
        sums = np.zeros((3,11,len(T)),dtype=np.longdouble)
        sums[2,0] = np.log(2.)
        for n,k,w in weights[case]:
            if k not in finite:
                size, links = graphs[k]
                m = glc.model(glc.unit_cell([1],coordinates="fractional"))
                sites = [m.add_spin(.5,[i/size]) for i in range(size)]
                for i,j,J in links:
                    m.add_exchange(sites[i],sites[j],[0],[[0,0,0],[0,0,0],[0,0,J]])
                c = glc.nlce(m,order=1,expansion=glc.cells(),temperatures=T,arithmetic="double")
                r = c.run(threads=1)
                curves = [r.energy_per_cell,r.heat_capacity(per="cell"),r.entropy(per="cell")]
                finite[k] = np.array([s.at_order(1) for s in curves],dtype=np.longdouble)
                finite[k][2] -= size*np.log(2.)
            sums[:,n] += w*finite[k]
        data[case] = sums.cumsum(axis=1)[:,8:].astype(float).tolist()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
