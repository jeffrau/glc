"""Gelfand, Solid State Commun. 98, 11 (1996). Transverse-field Ising chain, Eq. (9),

    H = -Σ_i σᶻ_i - λ Σ_<ij> σˣ_i σˣ_j.
Energy of a single flipped spin, expanded in λ about the state with every σᶻ = 1. The paper
does this through λ¹¹ as a test of its method.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
# σ = 2S, so the field on S is 2 and the exchange is -4.
model = glc.model(cell, spin=0.5, field=[0, 0, 2])
model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])

calc = glc.high_field(model, order=11)
calc.add_excitations()
hopping = calc.run().hopping

# Amplitude for the flipped spin to move r sites. It is the same for -r.
data = {r: [c.real for c in series] for (_, _, (r, _, _)), series in hopping.items() if r >= 0}

with open("result.json", "w") as f:
    json.dump(data, f)
