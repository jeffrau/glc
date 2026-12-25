"""Mikeska and Müller, Appl. Phys. A 74 (Suppl.), S580 (2002). Spin-1/2 zigzag chain, Sec. 3,

    H = Σ_n [J S_{1,n}·S_{2,n} + J1 S_{2,n}·S_{1,n+1} + J2 (S_{1,n}·S_{1,n+1} + S_{2,n}·S_{2,n+1})],
where n counts the dimers. Triplet energy through sixth order in J1 and J2 about isolated
dimers, with J = 1.
"""
import json
import glc

# Only distances between dimers matter, so both spins of a dimer get the same position.
cell = glc.unit_cell([1])
s1, s2 = cell.add_site([0]), cell.add_site([0])

# The expansion multiplies J1 and J2 together. At order n the energy is a polynomial of
# degree n in J1/J2, so seven ratios determine it through sixth order.
data = {}
for ratio in [-1, 0, 1, 2, 3, 4, 5]:  # J1/J2
    model = glc.model(cell, spin=0.5)
    model.add_exchange(s1, s2, [0], 1)
    if ratio:
        model.add_exchange(s2, s1, [1], ratio)
    model.add_exchange(s1, s1, [1], 1)
    model.add_exchange(s2, s2, [1], 1)

    calc = glc.local_product(model, blocks=[[s1, s2]], order=6)
    calc.add_excitations()
    result = calc.run()
    # Hopping of a triplet over r dimers. The three components are equivalent.
    data[ratio] = [[shift[0], [c.real for c in series]]
                   for (i, j, shift), series in result.hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump(data, f)
