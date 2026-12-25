"""Barnes, Dagotto, Riera and Swanson, Phys. Rev. B 47, 3196 (1993). Two-leg spin-1/2 ladder,

    H = J⊥ Σ_rungs S_i·S_j + J Σ_chains S_i·S_j,  Eqs. (2) and (3).
Ground-state energy and energy of one triplet, to second order in J/J⊥ about isolated
rungs, each in its singlet, with J⊥ = 1.
"""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)  # rung
model.add_exchange(a, a, [1], 1)  # chains
model.add_exchange(b, b, [1], 1)

# The rungs are the unperturbed blocks. The chain exchange is multiplied by J/J⊥.
calc = glc.local_product(model, blocks=[[a, b]], order=2)
calc.add_excitations()
result = calc.run()

# The three triplet states are equivalent. Keep the hopping of the first, by distance in rungs.
hopping = [[shift[0], [c.real for c in series]]
           for (i, j, shift), series in result.hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients, "hopping": hopping}, f)
