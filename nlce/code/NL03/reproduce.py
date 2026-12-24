import glc, json

with open("temperatures.json") as f:
    grid = json.load(f)
data = {}
cell = glc.unit_cell([1, 0], [.5, .75**.5], coordinates="fractional")
for p in ([0, 0], [.5, 0], [0, .5]):
    cell.add_site(p)
bonds = glc.neighbours(cell)
triangles = glc.simplices(3, bonds=bonds)

for name, spec in grid.items():
    j = spec["exchange"]
    m = glc.model(cell, spin=.5)
    m.add_exchange(bonds, [[j,0,0],[0,j,0],[0,0,1]])
    calc = glc.nlce(m, expansion=triangles, order=spec["order"], temperatures=spec["T"],
                    limits={"max_local_workspace_bytes": 24*1024**3})
    calc.add_observable(spec["axis"], glc.spin(spec["axis"]))
    data[name] = calc.run(threads=1).to_dict()

# Extensive responses of the occupied connected pieces in each vacancy pattern.
with open("geometry.json") as f:
    graph = json.load(f)
data["cells"] = {}
for key, (n, links) in graph["graphs"].items():
    cell = glc.unit_cell([1], coordinates="fractional")
    s = [cell.add_site([j/n]) for j in range(n)]
    m = glc.model(cell, spin=.5)
    for u, v in links:
        m.add_exchange(s[u], s[v], [0], 1)
    calc = glc.nlce(m, expansion=glc.cells(), order=1, temperatures=graph["temperatures"])
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=1)
    data["cells"][key] = dict(X=r.susceptibility("z", per="cell").at_order(1),
                              S=r.entropy(per="cell").at_order(1), C=r.heat_capacity(per="cell").at_order(1))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
