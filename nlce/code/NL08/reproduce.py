import glc, json
cell = glc.unit_cell([.5,.5,0], [.5,0,.5], [0,.5,.5], coordinates="fractional")
for p in ([0,0,0], [.5,0,0], [0,.5,0], [0,0,.5]):
    cell.add_site(p)
bonds = glc.neighbours(cell)
m = glc.model(cell,spin=.5)
m.add_exchange(bonds,1.)
tetra = glc.simplices(4, bonds=bonds)
with open("grids.json") as f:
    grids = json.load(f)
data = {}
for name, n, units in [("tetra",4,tetra), ("sixth",6,tetra), ("sites",8,glc.sites())]:
    c = glc.nlce(m, expansion=units, order=n, temperatures=grids[name], solver="ed",
                 arithmetic="double", dense_solver="auto", limits={"max_local_workspace_bytes":16*2**30})
    c.add_observable("z",glc.spin("z"))
    r = c.run(threads=1)
    curves = [("heat",r.heat_capacity()), ("entropy",r.entropy()), ("chi",r.susceptibility("z"))]
    data[name] = {o:[s.at_order(k) for k in range(1,n+1)] for o,s in curves}

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
