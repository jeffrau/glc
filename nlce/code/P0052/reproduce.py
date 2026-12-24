import glc, json
from math import fsum

with open("graphs.json") as f:
    graphs, weights, T = json.load(f)
E = {}
for name, (n, links) in graphs.items():
    m = glc.model(glc.unit_cell([1], coordinates="fractional"))
    s = [m.add_spin(.5,[k/n]) for k in range(n)]
    for i,j in links:
        m.add_exchange(s[i],s[j],[0],[[0,0,0],[0,0,0],[0,0,1]])
    c = glc.nlce(m, expansion=glc.cells(), order=1, temperatures=T, arithmetic="double")
    E[name] = c.run(threads=1).energy_per_cell.at_order(1)

# Each coefficient includes every embedding and connected site subtraction.
data = {n: [fsum(w*E[k][j] for k,w in terms.items()) for j in range(len(T))]
        for n,terms in weights.items()}

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
