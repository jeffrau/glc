"""Arai and Goodman. Two-sublattice Néel series, including unequal spins."""
import glc
import json

cells = {
    "chain": (glc.unit_cell([2]),[1]),
    "square": (glc.unit_cell([1,1],[1,-1]),[1,0]),
    "sc": (glc.unit_cell([1,1,0],[1,0,1],[0,1,1]),[1,0,0]),
    "bcc": (glc.unit_cell([2,0,0],[0,2,0],[0,0,2]),[1,1,1]),
}
data = {}
spins = [.5,1,1.5,2,2.5]
for name,(cell,b) in cells.items():
    left,right = cell.add_site([0,0,0]),cell.add_site(b)
    for i,s in enumerate(spins):
        for t in spins[i:]:
            m = glc.model(cell,sites={left:glc.spin_site(s),right:glc.spin_site(t)})
            m.add_exchange(glc.neighbours(cell),1)

            c = glc.ising(m,axes=[[0,0,1],[0,0,-1]],order=4,
                          algorithm="sites",symmetry=True)
            c.add_observable("neel",glc.spin("z", weights=[1,-1]))
            r = c.run(threads=1)
            data[f"{name}_{s}_{t}"] = [r.energy.coefficients,r.expectation("neel").coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
