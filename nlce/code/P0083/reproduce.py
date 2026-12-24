import glc, json
from itertools import combinations

with open("fields.json") as f:
    curves = json.load(f)
data = {}
for name, p in curves.items():
    cell = glc.unit_cell([0,1,1], [1,0,1], [1,1,0], coordinates="fractional")
    m = glc.model(cell)
    offsets = [[0,0,0],[-1,0,0],[0,-1,0],[0,0,-1]]
    sites = [m.add_spin(.5, [-.5*x for x in d], field=h) for d,h in zip(offsets,p["fields"])]
    a,b,c = p["J"]
    for shifts in [[offsets[0]]*4, offsets]:
        for i,j in combinations(range(4),2):
            shift = [y-x for x,y in zip(shifts[i],shifts[j])]
            m.add_exchange(sites[i],sites[j],shift,[[a,0,0],[0,b,0],[0,0,c]])
    tetra = glc.units([sites, [s.at(d) for s,d in zip(sites,offsets)]])
    T = [.08617333262145*t for t in p["T_K"]]
    calc = glc.nlce(m, expansion=tetra, order=4, betas=[1/t for t in T], arithmetic="floating",
                    limits={"nlce_plan_sectors":True,"nlce_sector_streaming":True})
    calc.add_expectation("M",glc.spin(p["axis"],weights=p["gprojections"]))
    data[name] = calc.run(threads=1).expectation("M").increments
with open("result.json","w") as f:
    json.dump(data, f)
