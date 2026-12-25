"""Fukumoto, J. Phys. Soc. Jpn. 70, 1397 (2001). Spin-1/2 Shastry-Sutherland model in a field H,

    ℋ = Σ_<ij> S_i·S_j + λ Σ_<<ij>> S_i·S_j - H Σ_i Sᶻ_i,
with the first sum over the bonds inside the dimers and the second over the next-nearest
neighbours, on orthogonal dimers. The paper keeps the singlet and the triplet state with Sᶻ = 1 of
each dimer. Energy of one such triplet, and interaction of two, through order 4 in λ.
"""
import json
import glc

# The dimers form a square lattice of unit spacing. A vertical dimer is centred at (0, 0) and a
# horizontal one at (1, 0).
a1, a2 = [1, 1], [-1, 1]
cell = glc.unit_cell(a1, a2)
vertical = [cell.add_site([0, -1/2]), cell.add_site([0, 1/2])]
horizontal = [cell.add_site([1/2, 0]), cell.add_site([3/2, 0])]

# In a field the triplet state with Sᶻ = 1 is the lowest excitation of a dimer, and so the only one
# that GLC keeps. The field commutes with the exchange and just lowers its energy by H. Any field
# below the gap serves.
field = 1/4
model = glc.model(cell, spin=0.5, field=[0, 0, field])
for dimer in (vertical, horizontal):
    model.add_exchange(*dimer, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # λ, between spins 1/√2 apart

# The exchange inside a dimer and the field are the unperturbed part. The rest is multiplied by λ.
calc = glc.local_product(model, blocks=[vertical, horizontal], order=4, symmetry=True)
calc.add_two_particle()
result = calc.run()

def real(series):
    return [c.real for c in series]

# Interaction of two triplets that stay where they are. One is on the vertical dimer at (0, 0). The
# first neighbour (1n) is the horizontal dimer at (1, 0), and the third neighbour (3n) the vertical
# dimer at (2, 0) = a1 - a2. Dimer 0 of a cell is the vertical one.
interaction = result.two_particle.interaction
pair_1n, pair_3n = (0, 1, (0, 0, 0)), (0, 0, (1, -1, 0))
stay = (0, 0, 0)
# One triplet does not hop at these orders, so its energy is the element that leaves it in place.
data = {"energy": result.energy.coefficients, "field": field,
        "triplet": real(result.hopping[0, 0, stay]),
        "1n": real(interaction[pair_1n, pair_1n, stay]),
        "3n": real(interaction[pair_3n, pair_3n, stay])}

with open("result.json", "w") as f:
    json.dump(data, f)
