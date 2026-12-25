"""Hellmund and Janke, Phys. Rev. E 67, 026118 (2003), Eq. (A1).

Four-state Potts model on the d-dimensional hypercubic lattice with diluted bonds, Eqs. (1) and (13),
    H = -Σ_<ij> J_ij δ(S_i, S_j),  S_i = 1, ..., 4,
where J_ij is J with probability P = 1 - p and zero with probability p.
Eq. (A1) is the inverse susceptibility through v¹⁸, v = (e^K - 1)/(e^K + 3), K = J/kT.

compare.py builds it through v⁷ from four open clusters: a bond, a square, a ring of six sites and
two squares that share an edge. Here GLC gives the correlations between the sites of each cluster in
powers of K, with all bonds occupied.
"""
import json
from itertools import combinations
import glc

q = 4
def ring(length):
    return [(i, (i + 1) % length) for i in range(length)]
# Number of sites and bonds.
clusters = {"bond": (2, [(0, 1)]), "square": (4, ring(4)), "ring": (6, ring(6)),
            "two squares": (6, ring(6) + [(0, 3)])}

# Operators that are 1 in state k and 0 in the others. Their products sum to δ(S_i, S_j).
states = {str(k): [[int(i == j == k) for i in range(q)] for j in range(q)] for k in range(q)}
no_energy = [[0]*q]*q

data = {}
for name, (N, bonds) in clusters.items():
    model = glc.model()
    sites = [model.add_local(no_energy, states) for _ in range(N)]
    for i, j in bonds:
        for k in states:
            model.add_product(sites[i], k, sites[j], k, [0], -1)
    calc = glc.high_temperature(model, order=7)
    calc.add_static_structure_factor({str(i): glc.operator(sites[i], "0") for i in range(N)})
    # Six sites have 4096 states. Two threads need 2 GB and eight more than 4 GB.
    result = calc.run(threads=2)
    data[name] = {"sites": N, "bonds": bonds, "correlations": [
        [i, j, [c.real for c in result.connected_correlation(str(i), str(j), [0])]]
        for i, j in combinations(range(N), 2)]}

with open("result.json", "w") as f:
    json.dump(data, f)
