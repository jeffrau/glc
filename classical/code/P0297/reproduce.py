"""Hellmund and Janke, Condens. Matter Phys. 8, 59 (2005), Figs. 3 and 5.

Bond-diluted q-state Potts models on the simple cubic lattice, Eqs. (1) and (4),
    H = -Σ_<ij> J_ij δ(s_i, s_j),  s_i = 1, ..., q,
where J_ij is J0 with probability 1 - p and zero with probability p. q = 2 is the Ising model.
The paper expands the susceptibility in v = (e^K - 1)/(e^K - 1 + q), K = J0/kT.

1. Undiluted clusters: a ring of four sites, a ring of six and two squares sharing an edge, for
   q = 2 and 4. GLC gives their correlations in powers of K. compare.py adds the dilution and builds
   the lattice series from them through v⁷. The paper goes to v¹⁹ for q = 2 and v¹⁸ for q = 4.
2. The undiluted Ising model on the lattice, in powers of K/2, through v¹⁹.
"""
import json
from itertools import combinations
import glc
import glc.experimental as ex

rings = {"square": 4, "hexagon": 6, "two squares": 6}
data = {}
for q in (2, 4):
    # Operators that are 1 in state a and 0 in the others. Their products sum to δ(s_i, s_j).
    states = {str(a): [[int(i == j == a) for i in range(q)] for j in range(q)] for a in range(q)}
    spin = glc.local_space([[0]*q]*q, states)
    data[q] = {}
    for name, N in rings.items():
        bonds = [(i, (i+1) % N) for i in range(N)]
        if name == "two squares":
            bonds.append((0, 3))  # the shared edge
        # The cluster is one cell of a chain with no bonds between cells.
        cell = glc.unit_cell([N])
        sites = [cell.add_site([i]) for i in range(N)]
        model = glc.model(cell, sites={site: spin for site in sites})
        for i, j in bonds:
            for a in states:
                model.add_product(sites[i], a, sites[j], a, [0], -1)

        calc = glc.high_temperature(model, order=7)
        # Correlations of state 0. The other states give the same.
        calc.add_static_structure_factor({str(i): glc.operator(site, "0") for i, site in enumerate(sites)})
        result = calc.run(threads=2)  # about 1 GB for each thread at q = 4
        data[q][name] = [[i, j, [c.real for c in result.connected_correlation(str(i), str(j), [0])]]
                         for i, j in combinations(range(N), 2)]

# In Ising spins S = ±1, -J0 δ(s_i, s_j) is -(J0/2) S_i S_j and a constant. This is a series in K/2.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
# The order counts two powers of 1/T that belong to the field.
calc = ex.renormalized_high_temperature(model, order=21, arithmetic="rational")
calc.add_observable("S", glc.spin("z"))
result = calc.run(threads=8)
data["lattice"] = [str(c) for c in result.susceptibility("S").coefficients[1:]]

with open("result.json", "w") as f:
    json.dump(data, f)
