"""Brenig and Honecker, Phys. Rev. B 65, 140407(R) (2002). Spin-1/2 checkerboard lattice, Eq. (1),

    H = Σ_l [½ (P²_{1234,l} - P²_{13,l} - P²_{24,l}) + j (P_{34,l}·P_{12,l+x} + P_{23,l}·P_{14,l+y})],
where P_{i..k,l} is the sum of the spins i, ..., k of the square l. The first term is a Heisenberg
exchange of 1 on the four sides of each square. The second couples facing sides of neighbouring
squares, every spin of one to every spin of the other.

Series in j about isolated squares, each in its singlet ground state, for the ground-state
energy and the hopping of the lowest triplet of a square.
"""
import json
import glc

# The squares form a square lattice. The spins 1, 2, 3, 4 go round a square as in Fig. 1.
cell = glc.unit_cell([1, 0], [0, 1])
s1, s2, s3, s4 = [cell.add_site(r) for r in ([0, 0], [0, 0.5], [0.5, 0.5], [0.5, 0])]
model = glc.model(cell, spin=0.5)
for i, j in [(s1, s2), (s2, s3), (s3, s4), (s4, s1)]:
    model.add_exchange(i, j, [0, 0], 1)
for side, facing, shift in [([s3, s4], [s1, s2], [1, 0]), ([s2, s3], [s1, s4], [0, 1])]:
    for i in side:
        for j in facing:
            model.add_exchange(i, j, shift, 1)

# Exchange inside a square is the unperturbed part. The rest is multiplied by j.
calc = glc.local_product(model, blocks=[[s1, s2, s3, s4]], order=7, symmetry=True)
calc.add_excitations()
result = calc.run(threads=8)

# The three triplet states are equivalent. Keep the hopping of the first.
hopping = [[shift[:2], [c.real for c in series]]
           for (a, b, shift), series in result.hopping.items() if a == b == 0]

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients, "hopping": hopping}, f)
