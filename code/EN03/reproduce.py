"""Kallin, Hastings, Melko and Singh, Phys. Rev. B 84, 165134 (2011), Table II.

Spin-1/2 XXZ antiferromagnet on the square lattice, with λ = Jxy/Jz,
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)].
Second Rényi entropy S_2 = -ln Tr ρ_A² of the ground state in powers of λ, about one of the
two Néel states. It has a term per unit length of a straight boundary of the region A and
a term for each right-angle corner. The paper goes to λ¹⁴ and this calculation to λ⁸.
"""
import json
import glc
from glc.experimental import renyi_entropy

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
# Turn the spins of one sublattice by π about y. The Néel state becomes uniform, Sˣ and Sᶻ
# change sign on that sublattice, and the entropy stays the same.
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
# GLC multiplies the terms that flip spins by λ.
calc = glc.ising(model, axes=[[0, 0, 1]], order=8)

# The boundaries run halfway between rows of sites. One gives the line term. Two
# perpendicular ones give a single corner, with the line terms subtracted.
x, y = ([1, 0], 0.5), ([0, 1], 0.5)
line = renyi_entropy(calc, planes=[x], indices=[2], threads=8).series(2)
corner = renyi_entropy(calc, planes=[x, y], indices=[2], threads=8).series(2)

with open("result.json", "w") as f:
    json.dump({"line": line.coefficients, "corner": corner.coefficients}, f)
