# Each graph contains 2n spins in complete strong dimers.
# Links give the two sites and the exchange class shown in Fig. 1.
import json
import glc

J = [1, 0.5, 0.5, 0.5]
with open("temperatures.json") as f:
    temperatures = json.load(f)
with open("geometry.json") as f:
    graphs = json.load(f)
# One open graph per isolated cell. Stream symmetry blocks for the thermal trace.
out = {"temperatures":temperatures, "graphs":{}}
for key in graphs:
    n, links = graphs[key]
    cell = glc.unit_cell([1], coordinates="fractional")
    sites = [cell.add_site([j/n]) for j in range(n)]
    m = glc.model(cell, spin=.5)
    for a,b,label in links:
        m.add_exchange(cell.bond(sites[a],sites[b],[0]), J[label-1])
    c = glc.nlce(m, order=1, expansion=glc.cells(), temperatures=temperatures,
                 arithmetic="double", limits={"nlce_sector_streaming":True, "nlce_plan_sectors":True})
    c.add_observable("z", glc.spin("z"))
    r = c.run(threads=1)
    out["graphs"][key] = dict(heat_capacity=r.heat_capacity(per="cell").at_order(1),
                              entropy=r.entropy(per="cell").at_order(1),
                              chi_z=r.susceptibility("z", per="cell").at_order(1))

with open("result.json","w") as f:
    json.dump(out, f, allow_nan=False)
