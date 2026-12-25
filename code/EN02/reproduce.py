"""Singh, Melko and Oitmaa, Phys. Rev. B 86, 075106 (2012), supplementary Tables I to IV.

Transverse-field Ising model on the square lattice, with Pauli matrices,
    H = -J Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i.
Second Rényi entropy S_2 = -ln Tr ρ_A² of the ground state, in powers of J/h about the
polarized state and in powers of h/J about the ordered state with all spins up. It has a term
per unit length of a straight boundary of the region A and a term for each right-angle corner.
The paper goes to (J/h)¹⁴ and (h/J)²⁴. This calculation goes to (J/h)¹² for the line, (J/h)¹⁰ for
the corner and (h/J)¹⁶ for both.
"""
import json
import glc
from glc.experimental import renyi_entropy

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
# J = h = 1. With S = σ/2 the field is 2 and the exchange -4.
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

# The line term at twelfth order needs 494,468 clusters, more than GLC allows by default.
high_12 = glc.high_field(model, order=12, limits={"max_clusters": 1_000_000})
high_10 = glc.high_field(model, order=10)
low = glc.ising(model, axes=[[0, 0, 1]], order=16)

# The boundaries run halfway between rows of sites. One gives the line term. Two
# perpendicular ones give a single corner, with the line terms subtracted.
x, y = ([1, 0], 0.5), ([0, 1], 0.5)
data = {}
for name, calc, planes in [("high_line", high_12, [x]), ("high_corner", high_10, [x, y]),
                           ("low_line", low, [x]), ("low_corner", low, [x, y])]:
    entropy = renyi_entropy(calc, planes=planes, indices=[2], threads=8)
    data[name] = entropy.series(2).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
