"""Harris, Phys. Rev. B 7, 3166 (1973). Alternating spin-1/2 Heisenberg chain, Eq. (1.1),

    H = 2J Σ_n S_{2n}·S_{2n-1} + 2J' Σ_n S_{2n}·S_{2n+1}.
Expansion in J'/J about isolated pairs, through third order, for the ground-state energy
and the hopping of one exciton, which is a triplet pair. Energies here are in units of 2J.
"""
import json
import glc

cell = glc.unit_cell([1])
# The paper's k counts phase per pair, so both spins of a pair get the same position.
a, b = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)

# The exchange inside a pair is the unperturbed part. The other is multiplied by J'/J.
calc = glc.local_product(model, blocks=[[a, b]], order=3)
calc.add_excitations()
result = calc.run()

# The three triplet states are equivalent. Keep the hopping of the first.
hopping = [[shift[0], [t.real for t in series]]
           for (i, j, shift), series in result.hopping.items() if i == j == 0]

data = {"energy_per_pair": result.energy_per_cell.coefficients, "hopping": hopping}
with open("result.json", "w") as f:
    json.dump(data, f)
