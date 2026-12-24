import glc, json

with open("graphs.json") as f:
    spec = json.load(f)
data = {}
for name,p in spec["runs"].items():
    data[name] = {}
    x,y,z = p["exchange"]
    for key in p["graphs"]:
        g = spec["graphs"][key]
        m = glc.model(glc.unit_cell([1],coordinates="fractional"))
        sites = [m.add_spin(.5,[i/g["sites"]]) for i in range(g["sites"])]
        for u,v in g["edges"]:
            m.add_exchange(sites[u],sites[v],[0],[[x,0,0],[0,y,0],[0,0,z]])
        # One open cell for each connected component surviving site deletion.
        c = glc.nlce(m, order=1, expansion=glc.cells(), temperatures=p["temperatures"],
                     arithmetic="double", dense_solver="auto",
                     limits=dict(nlce_plan_sectors=True,nlce_sector_streaming=True))
        if name=="chi":
            for axis in "xyz":
                c.add_expectation(axis,glc.spin(axis,weights=g["signs"]))
                c.add_susceptibility(axis)
        r = c.run(threads=1)
        print(name,key,[(a["mkl_blocks"],a["dense_blocks"]) for a in r.plan.orders],flush=True)
        if name=="chi":
            data[name][key] = [r.susceptibility(s,per="cell").at_order(1) for s in "xyz"]
        else:
            data[name][key] = r.heat_capacity(per="cell").at_order(1)
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
