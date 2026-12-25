"""Knetter and Uhrig, Eur. Phys. J. B 13, 209 (2000), cond-mat/9906243, Eq. (44) and Appendix C.

Dimerized and frustrated spin-1/2 chain, Eq. (4) with J = 1,
    H = Σ_i [S_{2i}·S_{2i+1} + λ S_{2i}·S_{2i-1} + λα (S_{2i}·S_{2i-2} + S_{2i-1}·S_{2i+1})].
Expansion in λ about isolated dimers: ground-state energy per spin to order 10 and hopping
amplitudes of one triplet to order 6.

The coefficients of λⁿ are polynomials in α. Each run has a fixed α, and compare.py fits
the polynomials.
"""
import json
import glc

cell = glc.unit_cell([1])
left, right = cell.add_site([0]), cell.add_site([1/2])

def expansion(alpha, order):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(left, right, [0], 1)  # the dimer
    model.add_exchange(right, left, [1], 1)
    for site in (left, right):
        model.add_exchange(site, site, [1], alpha)
    # Every exchange between dimers is multiplied by λ.
    return glc.local_product(model, blocks=[[left, right]], order=order)

data = {"energy": [], "hopping": []}

# Eq. (44) has the prefactor (1 - 2α)², so α = 1/2 is of no use here.
for alpha in [-1, -3/4, -5/8, -1/4, 0, 1/4, 5/8, 3/4, 1]:
    result = expansion(alpha, order=10).run()
    data["energy"].append([alpha, result.energy.coefficients])

for alpha in [-1/4, 0, 1/4, 1/2, 3/4, 1, 5/4]:
    calc = expansion(alpha, order=6)
    calc.add_excitations()
    hopping = calc.run().hopping
    # Amplitude for a triplet to move by j dimers. The three triplets are equivalent.
    # At α = 1/2 some amplitudes vanish and are not listed.
    data["hopping"].append([alpha, [[c.real for c in hopping.get((0, 0, (j, 0, 0)), [0]*7)]
                                    for j in range(7)]])

with open("result.json", "w") as f:
    json.dump(data, f)
