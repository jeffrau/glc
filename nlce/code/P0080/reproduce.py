"""Spin-½ random bonds. Each graph is one open cell. Its exchange is fixed across T."""
from itertools import product
import json, glc
import numpy as np

with open("uniform.json") as f:
    spec = json.load(f)

def thermal(edges, bonds, T, ising):
    model = glc.model()
    sites = [model.add_spin(.5) for _ in range(max(map(max,edges))+1)]
    for (i,j), J in zip(edges,bonds):
        exchange = [[0,0,0],[0,0,0],[0,0,J]] if ising else J
        model.add_exchange(sites[i],sites[j],[0],exchange)
    c = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T, arithmetic="double")
    r = c.run(threads=1)
    return np.array([r.energy_per_cell.at_order(1), r.entropy(per="cell").at_order(1),
                     r.heat_capacity(per="cell").at_order(1)])


def load(name):
    with open(name) as f:
        return json.load(f)

# Exact bimodal average. Gauge tree bonds positive for the zero-field Ising model.
shapes, T = load("blocks.json"), load("temperatures.json")
energies = []
for tree, loops in shapes["blocks"]:
    E = [thermal(tree + loops, (1,)*len(tree) + signs, T, True)[0]
         for signs in product((-1, 1), repeat=len(loops))]
    energies.append(np.mean(E, axis=0))
data = {key: sum(n*energies[int(i)] for i,n in weights.items()).tolist()
        for key, weights in shapes["sums"].items()}

# Heisenberg entropy. Count all sign choices, grouping only by graph symmetry.
plan = load("squares.json")
S = {}
for key, g in plan["clusters"].items():
    S[key] = sum(m * thermal(g["edges"], signs, plan["T"], False)[1]
                 for signs, m in g["signs"]) / 2**len(g["edges"])
data["Sq3"] = (1.5*S["10"] - 5*S["20"] + S["30"] + 2*S["31"]).tolist()

# Continuous disorder. Average extensive observables before linked subtraction.
def sample(key, rep):
    job = spec["jobs"][key]
    rng = np.random.default_rng([job["seed"],rep])
    net = np.array(spec["net22" if key.endswith("R") else "net"])
    # Independent digital shifts per bond, shared across T and corresponding graphs.
    u = ((net ^ rng.integers(256,size=net.shape[1])) + rng.random(net.shape[1])) / 256
    # I is Ising, H Heisenberg. A marks Appendix A and R the rectangle grid.
    center, half = (1., 1.5 if key.startswith("I") else 1.) if "A" in key else (0., 1.)
    J = center + half*(2*u-1)
    result = {}
    for i in job["ids"]:
        edges = spec["edges"][i]
        mean = sum(thermal(edges, row, job["T"], key.startswith("I")) for row in J)/len(J)
        # Remove one ideal-spin entropy per site before cluster subtraction.
        mean[1] -= (1+max(map(max,edges)))*np.log(2)
        result[str(i)] = mean.tolist()
    return result

data["uniform"] = {k: [sample(k,i) for i in range(16)] for k in spec["jobs"]}

# Independent cluster fluctuations for Fig. 6 at T = 1, before any subtraction.
propagation = load("propagation.json")
data["variance"] = {}
for i, (name, graph) in enumerate(propagation["graphs"].items()):
    edges = graph["edges"]
    rng = np.random.default_rng(25648+i)
    draws = rng.uniform(-1,1,(256,len(edges)))
    E = [thermal(edges,bonds,[1.],True)[0,0] for bonds in draws]
    data["variance"][name] = float(np.var(E,ddof=1))

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
