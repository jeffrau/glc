import glc, json
cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,1])
m = glc.model(cell)
a = m.add_spin(.5, [0,0,0])
for direction in ([1,0,0], [0,1,0], [0,0,1]):
    m.add_exchange(a, a, direction, 1)
temperatures = [.9,.95,1.,1.05,1.1]
c = glc.nlce(m, expansion=glc.sites(), temperatures=temperatures, order=8,
             symmetry=True, limits={"max_support_workspace_bytes": 12*1024**3,
                                    "max_clusters": 2000000})
c.add_static_structure_factor({"z":glc.spin("z")})
s = c.run(threads=3).variance("z", momentum=[.5,.5,.5])
with open("result.json", "w") as f:
    json.dump([s.at_order(n) for n in range(1,9)], f)
