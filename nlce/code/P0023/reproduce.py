import glc, json

# Open spin-one clusters. A conserved end pair of spin one restores −1 per pair.
with open("clusters.json") as f:
    clusters = json.load(f)
data = {}
for key, (n, offset, bonds, solver, limits) in clusters.items():
    m = glc.model(glc.unit_cell([1], coordinates="fractional"))
    s = [m.add_spin(1,[i/n]) for i in range(n)]
    for i,j,xy,z in bonds:
        m.add_exchange(s[i],s[j],[0],[[xy,0,0],[0,xy,0],[0,0,z]])
    c = glc.nlce(m, order=1, expansion=glc.cells(), ground_state=True,
                 solver=solver, limits=limits)
    data[key] = c.run(threads=1).energy_per_cell.at_order(1)[0] + offset
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
