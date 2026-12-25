"""Sahoo et al., Phys. Rev. B 93, 085120 (2016), Fig. 6.

Transverse-field Ising model on the square lattice at its critical point, Eq. (34),
    H = -h Σ_i σˣ_i - J Σ_<ij> σᶻ_i σᶻ_j,  h/J = 3.044.
Contribution of a right-angle corner to the ground-state Rényi entropy S_α, from a numerical
linked cluster expansion in rectangles. The order is the longer side of the rectangle.
The paper reaches order 7.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
# J = 1 and σ = 2S.
model = glc.model(cell, spin=0.5, field=[2*3.044, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
calc = glc.nlce(model, expansion=glc.rectangles(ordering="extent"), order=4, ground_state=True)

# The planes x = 1/2 and y = 1/2 meet at the corner. With two planes, GLC removes the entropy
# of the straight boundaries, as the paper does.
corner = [([1, 0], 0.5), ([0, 1], 0.5)]
indices = [i/20 for i in range(16, 81)]  # α from 0.8 to 4, the points read from the figure
result = glc.renyi_entropy(calc, planes=corner, indices=indices, threads=8)

data = {alpha: {n: result.entropy(alpha).at_order(n)[0] for n in (3, 4)} for alpha in indices}
with open("result.json", "w") as f:
    json.dump(data, f)
