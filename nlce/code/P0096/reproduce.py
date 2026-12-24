import json, glc
from itertools import combinations

with open("lattices.json") as f:
    geometry = json.load(f)
links, grid = geometry["links"], geometry["T"]
results = {}
for model, z in [("f3a",0),("s1a",.011/.0635)]:
    J = [[1,0,0],[0,1,0],[0,0,z]]
    limits = dict(nlce_plan_sectors=True,nlce_sector_streaming=True)
    m = glc.model(glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional"))
    offsets = [[0,0,0],[-1,0,0],[0,-1,0],[0,0,-1]]
    sites = [m.add_spin(.5,[-x/2 for x in d]) for d in offsets]
    for shifts in [[offsets[0]]*4,offsets]:
        for a,b in combinations(range(4),2):
            m.add_exchange(sites[a],sites[b],[y-x for x,y in zip(shifts[a],shifts[b])],J)
    units = glc.units([sites,[s.at(d) for s,d in zip(sites,offsets)]])
    c = glc.nlce(m, order=6, temperatures=grid[model+"_tet6"], expansion=units,
                 arithmetic="floating",limits=limits)
    results[model+"_tet6"] = c.run(threads=1).energy.increments
    for ground in [False, True]:
        T = None if ground else grid[model+"_hex2"]
        E = []
        for j,bonds in enumerate(links if ground else links[:2]):
            n = max(max(edge) for edge in bonds)+1
            m = glc.model(glc.unit_cell([1],coordinates="fractional"))
            sites = [m.add_spin(.5,[a/n]) for a in range(n)]
            for a,b in bonds:
                m.add_exchange(sites[a],sites[b],[0],J)
            opts = dict(limits)
            if model=="s1a" and j==4:
                opts["thermal_real_arithmetic"] = False
            c = glc.nlce(m, order=1, expansion=glc.cells(), temperatures=T,
                         ground_state=ground, arithmetic="floating", limits=opts)
            E.append(c.run(threads=1).energy_per_cell.at_order(1))
        results[model+("_ground" if ground else "_hex2")] = E
with open("result.json","w") as f:
    json.dump(results,f)
