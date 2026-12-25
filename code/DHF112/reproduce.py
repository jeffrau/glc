"""Brenig and Grzeschik, Phys. Rev. B 69, 064420 (2004). Crossed-chain model, Eq. (1).

Squares of four spins 1/2, numbered 1 to 4 clockwise from the bottom left, sit on the sites l of a
square lattice. With S_5 = S_1,
    H = Σ_l { Σ_i S_{i,l}·S_{i+1,l}
              + j1 (S_{2,l}·S_{1,l+y} + S_{3,l}·S_{4,l+y} + S_{3,l}·S_{2,l+x} + S_{4,l}·S_{1,l+x})
              + j2 (S_{2,l}·S_{4,l+y} + S_{3,l}·S_{1,l+y} + S_{3,l}·S_{1,l+x} + S_{4,l}·S_{2,l+x}) }.
Expansion in j1 and j2 about isolated squares: ground-state energy through order 6, and hopping
of one triplet through order 4 and, for j2 = 0, order 5.
"""
import json
import glc

x, y = [1, 0], [0, 1]
cell = glc.unit_cell(x, y)
square = [cell.add_site(r) for r in ([0, 0], [0, 0.5], [0.5, 0.5], [0.5, 0])]
s1, s2, s3, s4 = square

def expansion(j1, j2, order):
    model = glc.model(cell, spin=0.5)
    for a, b in [(s1, s2), (s2, s3), (s3, s4), (s4, s1)]:
        model.add_exchange(a, b, [0, 0], 1)
    for a, b, shift in [(s2, s1, y), (s3, s4, y), (s3, s2, x), (s4, s1, x)]:
        model.add_exchange(a, b, shift, j1)
    if j2:
        for a, b, shift in [(s2, s4, y), (s3, s1, y), (s3, s1, x), (s4, s2, x)]:
            model.add_exchange(a, b, shift, j2)
    # The squares are the unperturbed blocks. The rest is multiplied by λ.
    # Clusters related by the symmetries of the lattice are solved once.
    return glc.local_product(model, blocks=[square], order=order, symmetry=True)

# With couplings λ j1 and λ j2, order λⁿ holds all n+1 terms j1ⁿ⁻ᵐ j2ᵐ. Runs at n+1 ratios
# j2/j1 separate them, which takes 7 for the energy and 5 for the hopping.
data = {"energy": [], "hopping": []}
for ratio in [-1, -7/8, -1/2, 0, 1/2, 7/8, 1]:
    result = expansion(1, ratio, order=6).run(threads=8)
    data["energy"].append([ratio, result.energy.coefficients])

for ratio in [-1, -1/2, 0, 1/2, 1]:
    calc = expansion(1, ratio, order=4 if ratio else 5)
    calc.add_excitations()
    result = calc.run(threads=8)
    # The three triplet states are equivalent. Keep the hopping of the first.
    data["hopping"].append([ratio, [[shift[:2], [c.real for c in series]]
                            for (a, b, shift), series in result.hopping.items() if a == b == 0]])

with open("result.json", "w") as f:
    json.dump(data, f)
