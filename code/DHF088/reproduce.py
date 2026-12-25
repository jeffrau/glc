"""Wagner and Brenig, Phys. Rev. B 108, 115131 (2023). Spin-1/2 square-lattice bilayer, Eq. (1),

    H = J⊥ Σ_r S_r,1·S_r,2 + Σ_L=1,2 [J1 Σ_<r,r'> S_r,L·S_r',L + J2 Σ_<<r,r'>> S_r,L·S_r',L]
with J1 between nearest and J2 between next-nearest neighbours in each layer L. One-triplet
energy with J⊥ = 1 and J2 = κ J1, expanded in J1 through seventh order about isolated rungs.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
layers = [cell.add_site([0, 0]) for _ in range(2)]

data = {}
for kappa in [0.1, 0.5, 0.9]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(layers[0], layers[1], [0, 0], 1)
    for spin in layers:
        for shift in [[1, 0], [0, 1]]:
            model.add_exchange(spin, spin, shift, 1)
        for shift in [[1, 1], [1, -1]]:
            model.add_exchange(spin, spin, shift, kappa)

    # The rungs are the unperturbed blocks. The rest is multiplied by J1.
    # There are about 630,000 clusters, more than the default limit of 100,000.
    calc = glc.local_product(model, blocks=[layers], order=7, symmetry=True,
                             limits={"max_clusters": 3_000_000})
    calc.add_excitations()
    hopping = calc.run(threads=8).hopping
    # Amplitude for the triplet to move by a lattice vector. The three states are equivalent.
    data[kappa] = [[shift[:2], [c.real for c in series]]
                   for (i, j, shift), series in hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump(data, f)
