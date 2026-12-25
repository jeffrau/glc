"""Kallin, Hyatt, Singh and Melko, Phys. Rev. Lett. 110, 135702 (2013), Figs. 2, 3 and 4(a).

Transverse-field Ising model on the square lattice, Eq. (3), with Pauli matrices,
    H = -J Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i,
at and above the critical field h/J = 3.044. The ground states of m × n rectangles are combined
by inclusion and exclusion, Eqs. (1) and (2). The order O is the number of sites m·n. The paper
goes to 26 and this calculation to 12. Rényi entropy S_α = ln Tr(ρ_A^α)/(1 - α), or -Tr ρ_A ln ρ_A
at α = 1, per unit length of a straight boundary ("line") and of one right-angle corner with the
straight parts subtracted ("corner").
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# J = 1. Every field in the three figures.
fields = [3.044, 3.048, 3.05, 3.075] + [i/10 for i in range(31, 51)] + [i/2 for i in range(11, 21)]
# GLC's iterative solver does not converge at these fields. Full diagonalization is slower.
dense = [3.5, 4.8, 6.5, 7.5, 8.5, 9.0, 9.5, 10.0]

# The boundaries run halfway between rows of sites.
x, y = ([1, 0], 0.5), ([0, 1], 0.5)
indices = [1, 2, 10]
data = {}
for h in fields:
    # With S = σ/2 the field is 2h and the exchange -4.
    model = glc.model(cell, spin=0.5, field=[2*h, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    calc = glc.nlce(model, order=12, ground_state=True, expansion=glc.rectangles(),
                    solver="ed" if h in dense else "auto")
    data[h] = {}
    for quantity, planes in [("line", [x]), ("corner", [x, y])]:
        entropy = glc.renyi_entropy(calc, planes=planes, indices=indices, threads=8)
        data[h][quantity] = {a: {n: entropy.entropy(a).at_order(n)[0] for n in range(4, 13)}
                             for a in indices}

with open("result.json", "w") as f:
    json.dump(data, f)
