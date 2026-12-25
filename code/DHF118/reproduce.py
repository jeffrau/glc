"""Brenig, Phys. Rev. B 67, 064402 (2003), cond-mat/0208472. Lattice of spin-1/2 tetrahedra.

Eq. (1), with the unit cells l on a simple cubic lattice and x, y, z its unit vectors:
    H = Σ_l j0 (S_1l + S_3l)·(S_2l + S_4l) + j1 (S_1l·S_3l + S_2l·S_4l)
          + j2 (S_4l·S_1,l+x + S_3l·S_2,l+x + S_2l·S_1,l+y + S_3l·S_4,l+y)
          + j3 (S_3l·S_1,l+x+y + S_2l·S_4,l-x+y)
          + j4 (S_3l·S_1,l+x + S_2l·S_4,l+y)
          + j5 (S_2l + S_4l)·(S_1,l+z + S_3,l+z) + j6 Σ_i S_il·S_i,l+z.
Energy of one triplet through second order in j2 to j6 about isolated tetrahedra, with
j0 = 1. The coupling j1 is left out. In the lowest singlet and in the triplet of a tetrahedron
the pairs (1,3) and (2,4) both have spin 1, so j1 shifts the two levels equally and does not
enter at this order.
"""
import json
from itertools import combinations
import glc

x, y, z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
cell = glc.unit_cell(x, y, z)
# Corners of a square in the xy-plane, numbered as in Fig. 1.
S1, S2, S3, S4 = [cell.add_site(r) for r in ([0, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0], [0.5, 0, 0])]

bonds = {
    "2": [(S4, S1, x), (S3, S2, x), (S2, S1, y), (S3, S4, y)],
    "3": [(S3, S1, [1, 1, 0]), (S2, S4, [-1, 1, 0])],
    "4": [(S3, S1, x), (S2, S4, y)],
    "5": [(i, j, z) for i in (S2, S4) for j in (S1, S3)],
    "6": [(i, i, z) for i in (S1, S2, S3, S4)],
}

# One coupling alone gives its linear and squared terms. Two together give their product.
data = {}
for active in [*bonds, *combinations(bonds, 2)]:
    model = glc.model(cell, spin=0.5)
    for i, j in [(S1, S2), (S2, S3), (S3, S4), (S4, S1)]:
        model.add_exchange(i, j, [0, 0, 0], 1)
    for k in active:
        for i, j, shift in bonds[k]:
            model.add_exchange(i, j, shift, 1)

    calc = glc.local_product(model, blocks=[[S1, S2, S3, S4]], order=2)
    calc.add_excitations()  # The lowest excitation of a tetrahedron is the triplet.
    # The three triplet states are equivalent. Keep the hopping of the first.
    data["".join(active)] = [
        [shift, [c.real for c in series]]
        for (i, j, shift), series in calc.run().hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump(data, f)
