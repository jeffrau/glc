import glc, json, numpy as np
from itertools import combinations

with open("trees.json") as f:
    spec = json.load(f)
data = {}
for name,t in spec["trees"].items():
    # Equivalent leaves are symmetric in the unique positive ground state.
    sizes,blocks = t["sizes"],t["blocks"]
    marks = [] if t["order"]==1 else [orbit[0] for orbit in t["tetrahedron_orbits"]]
    data[name] = []
    for h in spec["fields"]:
        values = []
        for mark in [None]+marks:
            m = glc.model(glc.unit_cell([1],coordinates="fractional"),field=[2*h,0,0])
            sites = []
            for j,r in enumerate(sizes):
                pos = (j+1)/(2*len(sizes)+2)
                if mark is not None and j not in blocks[mark]:
                    pos += .5
                zz = 2*(np.arange(r+1)-r/2)**2-r/2
                sites.append(m.add_spin(r/2,[pos],onsite=np.diag(zz).tolist() if r>1 else None))
            for block in blocks:
                for a,b in combinations(block,2):
                    m.add_exchange(sites[a],sites[b],[0],[[0,0,0],[0,0,0],[0,0,4]])
            c = glc.nlce(m,order=1,expansion=glc.cells(),ground_state=True,
                         **(dict(solver="ed") if np.prod(np.add(sizes,1))==4096 and h>4 else dict(limits=dict(nlce_max_iterations=4000))))
            if mark is None:
                c.add_expectation("X",glc.spin([2,0,0]))
                value = c.run(threads=1).expectation("X",per="cell")
            else:
                cut = glc.renyi_entropy(c,planes=[([1],.5)],indices=[1],threads=1)
                value = cut.entropy(index=1)
            values.append(value.at_order(1)[0])
        data[name].append(values)
        print(name,h,values,flush=True)
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
