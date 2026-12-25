"""Fisch and Harris, Phys. Rev. Lett. 38, 785 (1977), Table I. Ising spin glass in d dimensions.

Hypercubic lattices, Eq. (9),
    H = J Σ_<ij> ε_ij S_i S_j,  S_i = ±1,  ε_ij = ±1 with equal probability.
The paper expands χ_Q = (1/N) Σ_ij [<S_i S_j>²] in w = tanh²(J/kT), through w¹⁰ with coefficients that
are polynomials in d. [...] is the average over the signs ε_ij.

compare.py builds the series from four open clusters: a bond, a square, two squares sharing an edge
and a cube. This gives all coefficients through w⁷ and the four highest powers of d in w⁸ to w¹⁰.
Here GLC gives ln Z and <S_i S_j> of each cluster in powers of K = J/kT, as exact fractions.

Turning S_i into -S_i changes the sign of every bond at site i. This can make ε = -1 on all bonds of a
spanning tree, so only the signs of the other bonds matter.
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
    for signs in product([-1, 1], repeat=len(others)):
        epsilon = dict(zip(others, signs))
        model = glc.model(cell, spin=0.5)
        for i, j in bonds:
            # S_i = 2Sᶻ_i for a spin 1/2, so J ε_ij S_i S_j is 4J ε_ij Sᶻ_i Sᶻ_j.
            model.add_exchange(sites[i], sites[j], [0],
                               [[0, 0, 0], [0, 0, 0], [0, 0, 4*epsilon.get((i, j), -1)]])

        # Order 9 determines ln Z and the correlations completely (see compare.py).
        calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor(S)
        result = calc.run()
        data[name].append({
            "log Z": [str(c) for c in result.log_partition().coefficients],  # per site, without ln 2
            "correlations": [[i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]]
                             for i, j in combinations(range(N), 2)]})

with open("result.json", "w") as f:
    json.dump(data, f)
