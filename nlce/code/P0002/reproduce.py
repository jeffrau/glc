import glc, json

with open("temperatures.json") as f:
    grid = json.load(f)
data = {}
cell = glc.unit_cell([1,0], [0,1])
a = cell.add_site([0,0])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), 1)
calc = glc.nlce(m, expansion=glc.sites(), order=13, temperatures=grid["unit"]["T"],
                symmetry=True, limits={"max_clusters": 4000000})
calc.add_observable("z", glc.spin("z"))
data["unit"] = calc.run(threads=1).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
