import json, glc
import numpy as np
from itertools import combinations, permutations, product
from functools import cache

corners = [(0, 0), (1, 0), (0, 1)]
steps = {(x-u, y-v) for x,y in corners for u,v in corners} - {(0, 0)}

def translate(g):
    x0, y0 = min(g)
    return frozenset((x-x0, y-y0) for x,y in g)

def incidence(g):
    # Equivalent relabelings share one finite calculation.
    verts = [{(x+i, y+j) for i,j in corners} for x,y in g]
    sites = set.union(*verts)
    links = [tuple(i for i,t in enumerate(verts) if s in t) for s in sites]
    tags = [sorted(len(b) for b in links if i in b) for i in range(len(g))]
    tags = [tuple(t) for t in tags]
    for _ in range(2):
        colors = [sorted(set(tags)).index(t) for t in tags]
        tags = [(c,tuple(sorted(colors[j] for b in links if i in b for j in b)))
                for i,c in enumerate(colors)]
    groups = [[i for i,t in enumerate(tags) if tuple(t) == a] for a in sorted(set(map(tuple,tags)))]
    return min(tuple(sorted(sum(1 << p.index(i) for i in b) for b in links))
               for order in product(*map(permutations,groups)) for p in [sum(order,())])

@cache
def support(n, links):
    # In the X basis, each triangle flips three physical spins. A mask records
    # which triangles have acted. Subtract the isolated field energy here.
    i = np.arange(2**n)
    field = [2*sum((b & y).bit_count()%2 for b in links) for y in range(len(i))]
    flips = np.zeros((len(i), len(i)))
    for t in range(n):
        flips[i, i ^ (1 << t)] = -1
    m = glc.model()
    s = m.add_local(np.diag(field), {"dJ": flips}, v=flips, physical_spins=len(links))
    c = glc.nlce(m, order=1, expansion=glc.cells(), ground_state=True, solver="ed")
    c.add_expectation("slope", glc.operator(s, "dJ"))
    r = c.run(threads=1)
    return np.array([r.energy_per_cell.values[0][0], r.expectation("slope", per="cell").values[0][0]])

# Group equivalent supports before subtraction. Only connected subgraphs
# have nonzero weights. One representative suffices for each incidence type.
from collections import defaultdict
weights, orders = {}, {}
graphs = {frozenset([(0, 0)])}
total = np.array([-1., 0.])
cutoff = 9
for n in range(1, cutoff + 1):
    groups = defaultdict(list)
    for g in sorted(graphs, key=sorted):
        groups[incidence(g)].append(g)
    for links, copies in groups.items():
        value = support(n, links).copy()
        for k in range(1,n):
            for h in combinations(copies[0],k):
                value -= weights.get(translate(h),0)
        for g in copies:
            weights[g] = value
        total += len(copies)*value
    orders[2*n] = dict(energy=total[0], slope=total[1], embeddings=len(graphs),
                       graphs=len(groups)+orders.get(2*n-2,{}).get("graphs",0))
    print(n, orders[2*n], flush=True)
    if n == cutoff:
        break
    graphs = {translate(g | {v}) for g in graphs for x,y in g for a,b in steps
              if (v := (x+a,y+b)) not in g}

with open("result.json", "w") as f:
    json.dump(dict(version=glc.__version__, orders=orders), f, allow_nan=False)
