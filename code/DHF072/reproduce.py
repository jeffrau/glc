"""Gelfand and Singh, cond-mat/9705122 (1997). Pickett's spin-1/2 Heisenberg model for CaV4O9.

The spins form a square lattice with one site in five missing, Fig. 1. The leading exchange J
joins each spin to the nearest two of the four spins around the same missing site, which form
a "metaplaquette". Nearest neighbours of the lattice, on different metaplaquettes, are
joined by λJ:
    H/J = Σ_metaplaquettes S_i·S_j + λ Σ_neighbours S_i·S_j.
Triplet gap at wavevector (0,0) through λ⁵, about isolated metaplaquettes.
"""
import json
import glc

# In units of the nearest-neighbour distance, the missing sites are at the origin of each cell.
cell = glc.unit_cell([2, 1], [-1, 2], coordinates="cartesian")
a, b, c, d = [cell.add_site(r) for r in ([1, 0], [0, 1], [-1, 0], [0, -1])]
model = glc.model(cell, spin=0.5)
for i, j in [(a, b), (b, c), (c, d), (d, a)]:
    model.add_exchange(i, j, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)

# The exchange inside a metaplaquette is the unperturbed part. The rest is multiplied by λ.
calc = glc.local_product(model, blocks=[[a, b, c, d]], order=5, symmetry=True)
calc.add_excitations()
point, = calc.run(threads=8).band_branches([[0, 0]])
triplet, = point["branches"]

with open("result.json", "w") as f:
    json.dump({"gap": triplet["energy"]}, f)
