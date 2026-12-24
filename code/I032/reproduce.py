"""Singh et al., Eqs. (2.1) and (2.2). Connected antiferromagnetic structure factors."""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
# Rotate alternate spins about y. The staggered z probe becomes uniform.
model.add_exchange(glc.neighbours(cell), [[-1,0,0], [0,1,0], [0,0,-1]])

data = {}
for key, axis, q, order in [("zz", "z", [0], 22), ("yy", "y", [0.5], 12)]:
    calc = glc.ising(model, axes=[[0,0,1]], order=order, algorithm="sites", symmetry=True)
    calc.add_static_structure_factor({key: glc.spin(axis)})
    r = calc.run(threads=4)
    data[key] = r.variance(key, momentum=q).coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
