"""Daboul, Chang and Aharony, arXiv:cond-mat/0408167 (2004), Tables 1-4.

Ising spin glass on the d-dimensional hypercubic lattice in zero field, Eq. (1),
    H = -Σ_<ij> J_ij S_i S_j,  S_i = ±1,
with independent random bonds from four symmetric distributions, Eqs. (10)-(13).
The tables list the susceptibility χ_EA through x¹³, x = (J/kT)², and through x¹⁵ for J_ij = ±J.

compare.py builds the bulk series from four open clusters: a bond, a square, two squares sharing an
edge and a cube. Here GLC gives log Z and <S_i S_j> of each cluster in powers of K = J/kT, as exact
fractions, for bonds of strength J and either sign. compare.py finds from the signs which bonds
enter each term, and then averages over the strength of each bond.

Turning S_i into -S_i changes the sign of every bond at site i. This can make all bonds of a
spanning tree positive, so only the signs of the other bonds matter.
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

    data[name] = {"sites": N, "tree": tree, "others": others, "runs": []}
    for signs in product([1, -1], repeat=len(others)):
        sign = dict(zip(others, signs))
        model = glc.model(cell, spin=0.5)
        for i, j in bonds:
            # S_i = 2Sᶻ_i for a spin 1/2, so -J_ij S_i S_j is -4 J_ij Sᶻ_i Sᶻ_j.
            J = sign.get((i, j), 1)
            model.add_exchange(sites[i], sites[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*J]])

        # Order 9 determines log Z and the correlations completely (see compare.py). Of GLC's
        # algorithms, abstract_graphs gives the correlations as exact fractions.
        calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor(S)
        result = calc.run()
        data[name]["runs"].append({
            "signs": signs,
            "log Z": [str(c) for c in result.log_partition().coefficients],  # per site
            "correlations": [[i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]]
                             for i, j in combinations(range(N), 2)]})

with open("result.json", "w") as f:
    json.dump(data, f)
