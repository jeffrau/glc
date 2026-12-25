"""Oitmaa and Singh, Phys. Rev. B 85, 014428 (2012). Heisenberg bilayer on the honeycomb lattice.

    H = J1 Σ_<ij>,a S^a_i·S^a_j + J⊥ Σ_i S^1_i·S^2_i,
Eq. (1) without second neighbours, where a = 1, 2 is the layer. Expansion in J1/J⊥ about singlets on
the J⊥ bonds. Energies of the two triplet bands in units of J⊥, to order 10 for spin 1/2 and
order 6 for spin 3/2.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
# The two honeycomb sites of a cell, each with a spin in layer 1 and in layer 2.
A1, A2 = cell.add_site([0, 0]), cell.add_site([0, 0])
B1, B2 = cell.add_site([1/3, 1/3]), cell.add_site([1/3, 1/3])

# The path Γ, K, M, Γ of Figs. 3 and 4 in reciprocal lattice units, with five steps on each side.
# With a the neighbour distance, K = (2π/3a, 0) is the middle of an edge of the Brillouin zone. The
# captions print M = (2π/3a, 2π/√3a), which is then equivalent to Γ. The text says that the two bands
# meet at M, so M is taken here as the corner (2π/3a, 2π/3√3a).
corners = [[0, 0], [1/2, 0], [2/3, 1/3], [0, 0]]
momenta = [[0, 0]]
for (x, y), (u, v) in zip(corners, corners[1:]):
    momenta += [[x + (u - x)*k/5, y + (v - y)*k/5] for k in range(1, 6)]

data = {}
for spin, order in [(0.5, 10), (1.5, 6)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(A1, A2, [0, 0], 1)  # J⊥
    model.add_exchange(B1, B2, [0, 0], 1)
    for shift in [[0, 0], [-1, 0], [0, -1]]:
        model.add_exchange(A1, B1, shift, 1)  # J1/J⊥ is the expansion variable.
        model.add_exchange(A2, B2, shift, 1)

    # Sparse storage of the perturbed states limits the memory at these orders.
    calc = glc.local_product(model, blocks=[[A1, A2], [B1, B2]], order=order, symmetry=True,
                             wave_storage="sparse")
    calc.add_excitations()
    points = calc.run(threads=8).band_branches(momenta)
    # Series of the lower and the upper band at each momentum. At M there is only one.
    data[spin] = [[point["branches"][k]["energy"] for k in (0, -1)] for point in points]

with open("result.json", "w") as f:
    json.dump(data, f)
