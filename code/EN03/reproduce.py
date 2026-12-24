"""Square XXZ antiferromagnet. Table II expands S₂ in λ = Jxy/Jz."""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
model = glc.model(cell, spin=0.5)
# Rotate one sublattice by π about y. The Néel reference now points along +z.
model.add_exchange(glc.neighbours(cell), [[-1,0,0], [0,1,0], [0,0,-1]])
calc = glc.ising(model, axes=[[0,0,1]], order=8)

x, y = ([1,0], 0.5), ([0,1], 0.5)  # Cut between neighboring rows or columns.
line = ex.renyi_entropy(calc, planes=[x], indices=[2], threads=4)
corner = ex.renyi_entropy(calc, planes=[x,y], indices=[2], threads=4)
with open("result.json", "w") as f:
    json.dump({"line": line.series(2).coefficients, "corner": corner.series(2).coefficients}, f)
