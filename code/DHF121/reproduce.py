"""Müller, Vekua and Mikeska, Phys. Rev. B 66, 134423 (2002), cond-mat/0206081.

Two-leg spin-1/2 ladder with cyclic four-spin exchange, Eqs. (1) and (2),
    H = J_rung Σ_i S_1i·S_2i + J_leg Σ_i (S_1i·S_1,i+1 + S_2i·S_2,i+1)
        + (J_ring/2) Σ_plaquettes (P + P⁻¹),
where P moves the four spins of a plaquette by one place around it. Energy of one triplet
through third order in α_L = J_leg/J_rung and α_R = J_ring/J_rung about isolated rungs,
with J_rung = 1.
"""
import json
from itertools import product
import numpy as np
import glc

# Two neighbouring rungs carry the spins i j on leg 1 and l k on leg 2, as in Eq. (2).
# A rung has the four states ↑↑, ↑↓, ↓↑, ↓↓. The left rung is |i l〉 and the right one |j k〉.
def permutation(move):
    """Matrix of |i j k l〉 → |move(i, j, k, l)〉 on the 16 states of two rungs."""
    index = lambda i, j, k, l: 8*i + 4*l + 2*j + k
    matrix = np.zeros((16, 16))
    for spins in product((0, 1), repeat=4):
        matrix[index(*move(*spins)), index(*spins)] = 1
    return matrix

P = permutation(lambda i, j, k, l: (l, i, j, k))
swap1 = permutation(lambda i, j, k, l: (j, i, k, l))
swap2 = permutation(lambda i, j, k, l: (i, j, l, k))

# For spins 1/2, S·S' = (exchange of the two spins)/2 - 1/4. The constant is kept on a rung,
# and left out on the legs, where it does not change the triplet energy.
rung = [[1/4, 0, 0, 0], [0, -1/4, 1/2, 0], [0, 1/2, -1/4, 0], [0, 0, 0, 1/4]]

# Operators |a〉〈b| on a rung. Products of two of them make up any coupling of two rungs.
units = {f"{a}{b}": [[int((m, n) == (a, b)) for n in range(4)] for m in range(4)]
         for a, b in product(range(4), repeat=2)}

data = []
# Four ratios of the couplings separate the four terms of third order.
for leg, ring in [(1, 0), (0, 1), (1, 1), (1, -1)]:
    coupling = leg*(swap1 + swap2)/2 + ring*(P + P.T)/2
    model = glc.model()  # a chain with one rung per cell
    site = model.add_local(rung, units)
    for a, b, c, d in product(range(4), repeat=4):
        if coupling[4*a + b, 4*c + d]:
            model.add_product(site, f"{a}{c}", site, f"{b}{d}", [1], coupling[4*a + b, 4*c + d])

    calc = glc.local_product(model, order=3)
    calc.add_excitations()
    # The three triplet states are equivalent. Keep the hopping of the first.
    hopping = [[shift[0], [c.real for c in series]]
               for (i, j, shift), series in calc.run().hopping.items() if i == j == 0]
    data.append({"leg": leg, "ring": ring, "hopping": hopping})

with open("result.json", "w") as f:
    json.dump(data, f)
