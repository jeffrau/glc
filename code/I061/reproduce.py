"""Partial sums of the local Néel moment near an open edge."""
import json
import glc

# Periodic along x only. A ten-site support cannot reach the far boundary from R ≤ 5.
cell = glc.unit_cell([2,0,0], [0,17,0], [0,0,20], dimension=1)
sites = [cell.add_site([x,y,0]) for y in range(16) for x in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell),1)
axes = [[0,0,(-1)**(x+y)] for y in range(16) for x in range(2)]
data = {}
for y in range(2,6):
    weights = [axis[2] if i//2==y else 0 for i,axis in enumerate(axes)]
    # Distinguishing rows along the strip exceeds 100,000 site clusters.
    calc = glc.ising(model, axes=axes, order=10, algorithm="sites", symmetry=True,
                     limits=dict(max_clusters=4_000_000))
    calc.add_observable("row",glc.spin("z", weights=weights))
    data[y] = calc.run(threads=10).to_dict()

# Rotate one sublattice to represent the bulk by a single site.
# Square lattice with a single site per cell.
square = glc.unit_cell([1,0], [0,1])
square.add_site([0,0])
bulk = glc.model(square, spin=0.5)
bulk.add_exchange(glc.neighbours(square), [[-1,0,0],[0,1,0],[0,0,-1]])
calc = glc.ising(bulk, axes=[[0,0,1]], order=10, algorithm="sites", symmetry=True)
calc.add_observable("row", glc.spin("z", weights=[2]))
data["bulk"] = calc.run(threads=1).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
