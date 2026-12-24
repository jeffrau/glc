import json, glc

with open("triangles.json") as f:
    spec = json.load(f)
data = {}
for panel, job in spec["jobs"].items():
    data[panel] = {}
    for key, g in spec["graphs"].items():
        m = glc.model()
        spins = [m.add_spin(.5) for _ in range(g["order"]+2)]
        for a,b,bond in g["edges"]:
            m.add_exchange(spins[a],spins[b],[0],job["J"][bond])
        c = glc.nlce(m, expansion=glc.cells(), order=1, temperatures=job["T"], arithmetic="double")
        data[panel][key] = c.run(threads=1).heat_capacity(per="cell").at_order(1)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
