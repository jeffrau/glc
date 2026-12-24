"""Weakly coupled chains. Energy and staggered moment in Figs. 3–4."""
import json
import glc

cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [0, 0, 3], dimension=2)
cell.add_site([0, 0])
cell.add_site([1, 0])
# Keep the positive direction first on each Cartesian axis.
bonds = sorted(glc.neighbours(cell), key=lambda bond: bond.vector, reverse=True)
along = [bond for bond in bonds if bond.vector[0]]
across = [bond for bond in bonds if bond.vector[1]]

data = {}
for ratio in [.01, .05, .10, .20, .25, .50, .75, .90, 1.0]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(along, 1)
    model.add_exchange(across, ratio)
    calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=10, symmetry=True,
                     algorithm="sites")
    calc.add_observable("staggered", glc.spin("z", weights=[1, -1]))
    data[ratio] = calc.run(threads=6).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
