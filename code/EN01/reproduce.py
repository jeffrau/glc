"""Singh, Hastings, Kallin and Melko, Phys. Rev. Lett. 106, 135701 (2011), Table I.

Spin-1/2 XXZ antiferromagnet on the square lattice,
    H = Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j + Δ Sᶻ_i Sᶻ_j),  Δ = 4.
High-temperature series through β¹¹, the paper's last order, for the second Rényi mutual
information between a region A and the rest B, Eq. (3),
    I_2 = S_2(A) + S_2(B) - S_2(AB),  S_2(ρ) = -ln Tr ρ².
It has a term per unit length of a straight boundary and a term for each right-angle corner.
"""
import json
import glc
from glc.experimental import renyi_mutual_information

Delta = 4
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[1, 0, 0], [0, 1, 0], [0, 0, Delta]])
calc = glc.high_temperature(model, order=11, arithmetic="rational")

# The boundaries run halfway between rows of sites. One gives the line term. Two
# perpendicular ones give a single corner, with the line terms subtracted.
x, y = ([1, 0], 0.5), ([0, 1], 0.5)
line = renyi_mutual_information(calc, planes=[x]).series(2)
corner = renyi_mutual_information(calc, planes=[x, y]).series(2)

# Exact fractions, as text.
with open("result.json", "w") as f:
    json.dump({"line": line.coefficients_text, "corner": corner.coefficients_text}, f)
