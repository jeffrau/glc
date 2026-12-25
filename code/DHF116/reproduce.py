"""Joshi, Coester, Schmidt and Vojta, Phys. Rev. B 91, 094404 (2015).

Spin-1/2 dimers on a hypercubic lattice in d dimensions, Eqs. (2) and (3),
    H = J Σ_i S_i1·S_i2 + Σ_<ij> (K11 S_i1·S_j1 + K22 S_i2·S_j2),
with K11 = K(1+κ) and K22 = K(1-κ). The dimers form a two-leg ladder (d = 1), a bilayer
(d = 2) and its analogue in d = 3. The expansion is in k = K/J about independent singlets,
with J = 1: the ground-state energy through k⁷ and the energy of one triplet through k⁵.
"""
import json
import glc

data = {}
for d in 1, 2, 3:
    axes = [[int(i == j) for j in range(d)] for i in range(d)]
    cell = glc.unit_cell(*axes)
    # The two spins of a dimer. Hopping is counted in cells, so their distance plays no part.
    spin1, spin2 = cell.add_site([0]*d), cell.add_site([0.25]*d)

    # Exchanging the two layers turns κ into -κ. Through k⁷ the series are therefore
    # polynomials in κ² of degree 3 at most, and four values of κ determine them.
    for kappa in 0, 0.5, 0.75, 1:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(spin1, spin2, [0]*d, 1)
        for step in axes:
            model.add_exchange(spin1, spin1, step, 1 + kappa)
            model.add_exchange(spin2, spin2, step, 1 - kappa)

        calc = glc.local_product(model, blocks=[[spin1, spin2]], order=7)
        energy = calc.run().energy_per_cell.coefficients

        calc = glc.local_product(model, blocks=[[spin1, spin2]], order=5)
        calc.add_excitations()
        result = calc.run()
        # The three triplet states are equivalent. Keep the hopping of the first.
        hopping = [[shift, [c.real for c in series]]
                   for (i, j, shift), series in result.hopping.items() if i == j == 0]
        data[f"{d}D kappa={kappa}"] = {"energy": energy, "hopping": hopping}

with open("result.json", "w") as f:
    json.dump(data, f)
