import glc, json
from collections import Counter
from math import sqrt

with open("triangles.json") as f:
    kagome = json.load(f)
data = {}
for name, graph in kagome["graphs"].items():
    m = glc.model(glc.unit_cell([1,0], [.5,sqrt(3)/2], coordinates="fractional"))
    a = [m.add_spin(.5,r) for r in graph["basis"]]
    degree = Counter(i for edge in graph["edges"] for i in edge)
    bonds, tensors = [], []
    for i,j in graph["edges"]:
        link = m.add_exchange(a[i],a[j],[0,0],1.)
        # Count oxygen probes sharing exactly one endpoint with this bond.
        w = degree[i] + degree[j] - 2 - graph["baseline"]
        if w:
            bonds.append(link.bond)
            tensors.append([[0,0,0],[0,0,0],[0,0,w]])
    calc = glc.nlce(m, order=1, expansion=glc.cells(), temperatures=kagome["T"],
                    arithmetic="double", limits={"nlce_sector_streaming": True, "nlce_batch_columns": 8})
    if bonds:
        calc.add_expectation("owned_z",glc.bond_operator(bonds,tensors=tensors))
    r = calc.run(threads=1)
    energy = r.energy_per_cell.at_order(1)
    z = r.expectation("owned_z",per="cell").at_order(1) if bonds else [0.]*len(energy)
    data[name] = [energy,z]
with open("result.json","w") as f:
    json.dump(data,f)
