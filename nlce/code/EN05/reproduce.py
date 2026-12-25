"""Kallin, Hyatt, Singh and Melko, Phys. Rev. Lett. 110, 135702 (2013), Figs. 2, 3 and 4(a).

Transverse-field Ising model on the square lattice, Eq. (3), with Pauli matrices,
    H = -J Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i,
at and above the critical field h/J = 3.044. The ground states of m × n rectangles are combined
by inclusion and exclusion, Eqs. (1) and (2). The order O is the number of sites m·n. Rényi
entropy S_α = ln Tr(ρ_A^α)/(1 - α), or -Tr ρ_A ln ρ_A at α = 1, per unit length of a straight
boundary ("line") and of one right-angle corner with the straight parts subtracted ("corner").
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# The boundaries run halfway between rows of sites.
x, y = ([1, 0], 0.5), ([0, 1], 0.5)

# J = 1. Fig. 3 has the corner at h = 3.044, Fig. 2 at the other fields, and Fig. 4(a) the line.
corner_fields = [3.044, 3.05] + [i/10 for i in range(31, 51)] + [i/2 for i in range(11, 21)]
runs = [("corner", h, [x, y], [1, 2, 10] if h == 3.044 else [2]) for h in corner_fields]
runs += [("line", h, [x], [1]) for h in (3.048, 3.075, 3.1)]
# At some fields GLC's iterative solver does not converge for one of the rectangles. Complex
# arithmetic cures that at the fields listed here, and full diagonalization at h = 10. Above
# h = 8.5 it still fails for 14 sites, so these fields stop at order 12.
complex_arithmetic = [3.5, 4.8, 6, 6.5, 7, 7.5, 8.5, 9, 9.5]

data = {"corner": {}, "line": {}}
for quantity, h, planes, indices in runs:
    # With S = σ/2 the field is 2h and the exchange -4.
    model = glc.model(cell, spin=0.5, field=[2*h, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    order = 16 if h < 9 else 12
    calc = glc.nlce(model, order=order, ground_state=True, expansion=glc.rectangles(),
                    solver="ed" if h == 10 else "auto",
                    limits={"thermal_real_arithmetic": False} if h in complex_arithmetic else None)
    entropy = glc.renyi_entropy(calc, planes=planes, indices=indices, threads=8)
    data[quantity][h] = {a: {n: entropy.entropy(a).at_order(n)[0] for n in range(4, order + 1)}
                         for a in indices}

with open("result.json", "w") as f:
    json.dump(data, f)
