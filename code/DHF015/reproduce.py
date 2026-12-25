"""Zheng, Hamer, Singh, Trebst and Monien, Phys. Rev. B 63, 144410 (2001).

Transverse Ising chain, Eq. (57),
    H = Σ_i (1 - σᶻ_i) - λ Σ_i σˣ_i σˣ_{i+1},
expanded in λ about the state with every spin up. A particle is a flipped spin. This
calculates the irreducible interaction Δ₂ between two particles, Eq. (28): the part of the
two-particle Hamiltonian left after taking out the ground-state energy and the energy and
hopping of each particle on its own.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
# The field is along x and the Ising coupling along z, the reverse of the paper.
# With σ = 2S, the field on S is 2 and the exchange -4. The constant is left out.
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

calc = glc.high_field(model, order=6)  # Table I stops at λ⁶.
calc.add_two_particle()
interaction = calc.run().two_particle.interaction

# Matrix elements between unordered pairs. With one site per cell, a pair is given by the
# distance between its two particles, and shift is the column pair's first site minus the row's.
data = [{"from": column[2][0], "to": row[2][0], "shift": shift[0], "series": [c.real for c in series]}
        for (row, column, shift), series in interaction.items()]
with open("result.json", "w") as f:
    json.dump(data, f)
