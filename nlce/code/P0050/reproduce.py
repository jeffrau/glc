import glc, json
from itertools import combinations

with open("models.json") as f:
    jobs = json.load(f)
cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")
sites = [cell.add_site(p) for p in ([0,0,0],[.5,0,0],[0,.5,0],[0,0,.5])]
offsets = [[0,0,0],[-1,0,0],[0,-1,0],[0,0,-1]]
units = glc.units([sites,[s.at(t) for s,t in zip(sites, offsets)]])
data = {}
for name, p in jobs.items():
    m = glc.model(cell, spin=.5)
    x,y,z = [e * 11.604518121550083 for e in p["J_meV"]]
    for shifts in [[(0,0,0)]*4, offsets]:
        for i,j in combinations(range(4),2):
            delta = [b-a for a,b in zip(shifts[i],shifts[j])]
            m.add_exchange(sites[i],sites[j],delta,[[x,0,0],[0,y,0],[0,0,z]])
    if p["H_T"]:
        for s,w in zip(sites,p["weights"]):
            h = p["H_T"] * 0.6717138156258398 * w
            m.set_field(s,[h*u for u in p["moment"]])
    c = glc.nlce(m, expansion=units, order=p["order"], temperatures=p["temperatures"],
                 solver="ed", arithmetic="double", dense_solver="auto", limits={'nlce_plan_sectors': True})
    if p["family"] == "kubo":
        c.add_observable("M",glc.spin(p["moment"],weights=p["weights"]))
    r = c.run(threads=1)
    print(name,[(a["mkl_blocks"],a["dense_blocks"]) for a in r.plan.orders],flush=True)
    grid = r.susceptibility("M") if p["family"] == "kubo" else r.heat_capacity().euler(start=3)
    data[name] = {n:grid.at_order(n) for n in r.orders if n >= 3}
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
