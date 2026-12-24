"""Table I, FCC finite-spin planar exchange in units of the bare bond."""
import glc, json

cell = glc.unit_cell([0,1,1], [1,0,1], [1,1,0])
cell.add_site([0,0,0])
data = {}
for s, n in [(0.5,10), (1,10), (1.5,9), (2,9), (3,8), (4,7), (6,6), (8,6)]:
    model = glc.model(cell, spin=s)
    model.add_exchange(glc.neighbours(cell), [[-1,0,0],[0,-1,0],[0,0,0]])
    # The FCC lattice has over twenty million clusters at order ten.
    c = glc.high_temperature(model, order=n, symmetry=True, limits=dict(max_clusters=25_000_000))
    data[f"fcc_xy_{int(2*s)}"] = c.run(threads=4).log_partition().coefficients
with open("result.json","w") as f:
    json.dump(data, f)
