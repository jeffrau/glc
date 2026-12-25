"""Müller and Mikeska, J. Phys.: Condens. Matter 12, 7633 (2000). Spin-1/2 zigzag chain, Eq. (1),

    H = Σ_i [J S_{1,i}·S_{2,i} + J1 S_{1,i}·S_{2,i+1} + J2 (S_{1,i}·S_{1,i+1} + S_{2,i}·S_{2,i+1})],
where i counts the dimers. Triplet energy through third order in J1 and J2 about isolated
dimers, with J = 1.
"""
import json
import glc

# Only distances between dimers matter, so both spins of a dimer get the same position.
cell = glc.unit_cell([1])
s1, s2 = cell.add_site([0]), cell.add_site([0])

# The paper's result is written in X = J1 and Y = J2 - J1/2. The expansion multiplies both
# together. At order n and Y = 1 the energy is a polynomial of degree n in X, so four values
# of X determine it through third order.
data = {}
for X in [-1, -0.5, 0.5, 1]:
    J1, J2 = X, 1 + X/2
    model = glc.model(cell, spin=0.5)
    model.add_exchange(s1, s2, [0], 1)
    model.add_exchange(s1, s2, [1], J1)
    model.add_exchange(s1, s1, [1], J2)
    model.add_exchange(s2, s2, [1], J2)

    calc = glc.local_product(model, blocks=[[s1, s2]], order=3)
    calc.add_excitations()
    result = calc.run()
    # Hopping of a triplet over r dimers. The three components are equivalent.
    data[X] = [[shift[0], [c.real for c in series]]
               for (i, j, shift), series in result.hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump(data, f)
