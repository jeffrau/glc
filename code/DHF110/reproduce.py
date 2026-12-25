"""Piekarewicz and Shepard, Phys. Rev. B 58, 9326 (1998). Two-leg spin-1/2 ladder, Eq. (1),

    H = J∥ Σ S_i·S_j (along the legs) + J⊥ Σ S_l·S_j (on the rungs).
Ground-state energy, triplet gap and triplet dispersion in two expansions, H = H0 + λV.
  Rung basis       H0 has the rungs, with J⊥ = 1. V has the legs, and λ = J∥/J⊥.
  Plaquette basis  J∥ = J⊥ = 1. H0 has pairs of neighbouring rungs, Eq. (6). λ multiplies the leg
                   exchange that joins these four-spin plaquettes, and the ladder is at λ = 1.
"""
import json
import glc

def excitations(calc, lowest):
    """Series of one triplet: energy at the momentum of its minimum, and hopping by x blocks."""
    calc.add_excitations()
    result = calc.run(threads=8)
    minimum, = result.branches([lowest])
    # The three triplet states are equivalent. Keep the hopping of the first.
    hopping = [[shift[0], [c.real for c in series]]
               for (i, j, shift), series in result.hopping.items() if i == j == 0]
    return result, {"gap": minimum.energy.coefficients, "hopping": hopping}

# Rung basis. The triplet has its lowest energy at k = π, which is 1/2 in units of 2π.
cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(leg1, leg2, [0], 1)
model.add_exchange(leg1, leg1, [1], 1)
model.add_exchange(leg2, leg2, [1], 1)
calc = glc.local_product(model, blocks=[[leg1, leg2]], order=7)
result, rung = excitations(calc, 1/2)
rung["energy"] = result.energy.coefficients

# Plaquette basis. A cell has two rungs, a-b and c-d, and the minimum is at k = 0.
cell = glc.unit_cell([2])
a, b, c, d = [cell.add_site([x]) for x in (0, 0, 1, 1)]
model = glc.model(cell, spin=0.5)
for i, j in [(a, b), (c, d), (a, c), (b, d)]:
    model.add_exchange(i, j, [0], 1)
model.add_exchange(c, a, [1], 1)
model.add_exchange(d, b, [1], 1)
calc = glc.local_product(model, blocks=[[a, b, c, d]], order=4)
result, plaquette = excitations(calc, 0)
# The paper goes further for the ground-state energy alone.
calc = glc.local_product(model, blocks=[[a, b, c, d]], order=11)
plaquette["energy"] = calc.run(threads=8).energy.coefficients

# The paper's own method for the energy: open ladders of 5 and 6 plaquettes. Their difference is the
# energy of one plaquette in the infinite ladder, through order 11.
open_ladders = {}
for n in (5, 6):
    cell = glc.unit_cell([2*n])
    blocks = [[cell.add_site([x]) for x in (2*i, 2*i, 2*i + 1, 2*i + 1)] for i in range(n)]
    model = glc.model(cell, spin=0.5)
    for a, b, c, d in blocks:
        for i, j in [(a, b), (c, d), (a, c), (b, d)]:
            model.add_exchange(i, j, [0], 1)
    for (a, b, c, d), (a2, b2, c2, d2) in zip(blocks, blocks[1:]):
        model.add_exchange(c, a2, [0], 1)
        model.add_exchange(d, b2, [0], 1)
    calc = glc.local_product(model, blocks=blocks, order=11)
    open_ladders[n] = calc.run(threads=8).energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump({"rung": rung, "plaquette": plaquette, "open": open_ladders}, f)
