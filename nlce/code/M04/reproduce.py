import glc, json

with open("temperatures.json") as f:
    grid = json.load(f)
data = {}

patch = glc.unit_cell([6,0], [0,6])
for x in range(4):
    for y in range(4):
        patch.add_site([x,y])
bulk = glc.unit_cell([1,0], [0,1])
bulk.add_site([0,0])
for name, cell in [("open", patch), ("bulk", bulk)]:
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell), 1)
    c = glc.nlce(m, expansion=glc.sites(), symmetry=True, order=11, temperatures=grid[name]["T"])
    data[name] = c.run(threads=3).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
