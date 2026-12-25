"""Fisch, Phys. Rev. B 44, 652 (1991), Tables I-VI.

±J random-bond Ising model on hypercubic lattices in d = 3, 4 and 5, Eqs. (1) and (2),
    H = -Σ_<ij> J_ij S_i S_j,  S_i = ±1,
where J_ij is J with probability p and -J with probability 1 - p. The series are in powers of
w = tanh(J/T) and 2p - 1. The paper goes to w¹⁵ for χ and w¹⁴ for χ_Q.

GLC does not average over the bond signs. compare.py builds the lattice series, through w⁷ for χ
and w⁶ for χ_Q (w¹⁴ at p = 1/2), from four open clusters: a bond, a square, two squares sharing an
edge and a cube. Here GLC gives log Z and <S_i S_j> of each cluster in powers of K = J/T, as
exact fractions.

Turning S_i into -S_i changes the sign of every bond at site i. This can make all bonds of a
spanning tree positive, so GLC only needs every choice of the signs of the other bonds.
"""
import json
from itertools import combinations, product
import glc

clusters = {"bond": (2,), "square": (2, 2), "two squares": (2, 3), "cube": (2, 2, 2)}
data = {}
for name, shape in clusters.items():
    points = list(product(*(range(length) for length in shape)))
    N = len(points)
    bonds = [(i, j) for i, j in combinations(range(N), 2)
             if sum(abs(a - b) for a, b in zip(points[i], points[j])) == 1]
    # One bond from each site to an earlier one makes a spanning tree.
    tree = [next(bond for bond in bonds if bond[1] == j) for j in range(1, N)]
    others = [bond for bond in bonds if bond not in tree]

    # The cluster is one cell of a chain with no bonds between cells.
    cell = glc.unit_cell([N])
    sites = [cell.add_site([i]) for i in range(N)]
    S = {str(i): glc.spin("z", weights=[2 if j == i else 0 for j in range(N)]) for i in range(N)}

    data[name] = []
    for signs in product([1, -1], repeat=len(others)):
        sign = {**dict.fromkeys(tree, 1), **dict(zip(others, signs))}
        model = glc.model(cell, spin=0.5)
        for i, j in bonds:
            # S_i = 2Sᶻ_i for a spin 1/2, so -J_ij S_i S_j is -4 J_ij Sᶻ_i Sᶻ_j.
            model.add_exchange(sites[i], sites[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign[i, j]]])

        # Order 9 determines log Z and the correlations completely (see compare.py).
        calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor(S)
        result = calc.run()
        data[name].append({
            "bonds": [[i, j, sign[i, j]] for i, j in bonds],
            "log Z": [str(c) for c in result.log_partition().coefficients],  # per site
            "correlations": [[i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]]
                             for i, j in combinations(range(N), 2)]})

with open("result.json", "w") as f:
    json.dump(data, f)
