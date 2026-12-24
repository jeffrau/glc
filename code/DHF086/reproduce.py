import json, glc
outputs = {}

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,2], dimension=2)
cell.add_site([0,0])
model = glc.model(cell, spin=0.5, field=[-2,0,0])
model.add_exchange(glc.neighbours(cell), [[0,0,0], [0,0,0], [0,0,-1]])

limits = dict(max_clusters=6_000_000, kernel_cache_bytes=8*1024**3)
calc = glc.ising(model, axes=[[0,0,1]], order=24, algorithm="sites", symmetry=True, limits=limits)
calc.add_excitations()
result = calc.run(threads=16)
outputs["sites24"] = result.to_dict()

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2], dimension=2)
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[-2, 0, 0])  # h multiplies σˣ.
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
calc = glc.ising(model, axes=[[0, 0, 1]], order=10, symmetry=True)
# Two adjacent flips break six bonds of cost 1/2. A separated pair costs four.
calc.add_isolated_pair(bare_energy=3, momenta=[[0, 0]])
result = calc.run(threads=8)

outputs["pair"] = result.to_dict()

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
