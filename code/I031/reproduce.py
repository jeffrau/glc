"""Singh, Table I. Equal-time transverse correlations through ninth order in Jxy/Jz."""
import json
import glc

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
model = glc.model(cell, spin=0.5)
# Rotating one sublattice by π about y preserves Sy and aligns both reference spins.
model.add_exchange(glc.neighbours(cell), [[-1,0,0], [0,1,0], [0,0,-1]])
calc = glc.ising(model, axes=[[0,0,1]], order=9, algorithm="sites", symmetry=True)
calc.add_static_structure_factor({"y": glc.spin("y")})
r = calc.run(threads=4)

# Axial symmetry gives Sxx = Syy. Both transverse means vanish.
pairs = [[d,[2*z.real for z in row]] for d,row in r.connected_correlations("y","y").items()]
with open("result.json", "w") as f:
    json.dump(pairs, f, allow_nan=False)
