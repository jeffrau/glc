"""Arlego and Brenig, arXiv:cond-mat/0509371 (2005). Tetrahedral spin-1/2 chain, Eq. (1),

    H/J1 = Σ_l [P_1l·P_2l + (a/2)(P_1l² + P_2l² - 3) + b P_2l·P_1,l+1],
where P_1l and P_2l are the total spins of two opposite edges of tetrahedron l, a = J2/J1
and b = J3/J1. The edge spins are conserved. In the dimer phase they all equal 1, which
leaves a spin-1 chain with alternating exchange 1 and b. The a term is then the constant a/2
per tetrahedron and is left out.

Ground-state energy and triplet dispersion through b⁷ about isolated tetrahedra.
"""
import json
import glc

cell = glc.unit_cell([1])
P1, P2 = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=1)
model.add_exchange(P1, P2, [0], 1)
model.add_exchange(P2, P1, [1], 1)

# Exchange inside a tetrahedron is the unperturbed part. The rest is multiplied by b.
calc = glc.local_product(model, blocks=[[P1, P2]], order=7)
calc.add_excitations()  # The lowest excitation of a tetrahedron is the triplet.
result = calc.run()

# The three triplet states are equivalent. Keep the hopping of the first.
hopping = [[shift[0], [c.real for c in series]]
           for (i, j, shift), series in result.hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump({"energy": result.energy_per_cell.coefficients, "hopping": hopping}, f)
