"""Klein, Adler, Aharony, Harris and Meir, Phys. Rev. B 43, 11249 (1991), Table III.

Ising spin glass on hypercubic lattices in any dimension d, Eq. (1.1) without a field,
    H = -Σ_<ij> J_ij S_i S_j,  S_i = ±1,
where J_ij is J or -J with equal probability. The series are in powers of w = tanh²(J/kT).

GLC does not average over the bond signs, so compare.py builds the lattice up from the open
clusters below. Here GLC gives log Z and <S_i S_j> on each of them in powers of K = J/kT, as
exact fractions.

Turning S_i into -S_i changes the sign of every bond at site i. This can make all bonds of a
spanning tree positive, so only the signs of the other bonds matter.
"""
import json
from itertools import combinations, product
import glc

# Points of the hypercubic lattice. Every point has a neighbour earlier in its list.
boxes = {  # for the second derivative Γ_2
    "bond": list(product(range(2))),
    "square": list(product(range(2), range(2))),
    "two squares": list(product(range(2), range(3))),
    "cube": list(product(range(2), range(2), range(2))),
}
trees = {  # with the bond and the square, for Γ_3 and Γ_4
    "chain 2": [(0, 0), (1, 0), (2, 0)],
    "chain 3": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "chain 4": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)],
    "star 3": [(0, 0), (1, 0), (0, 1), (-1, 0)],
    "star 4": [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)],
    "branched": [(0, 0), (1, 0), (0, 1), (-1, 0), (2, 0)],  # star 3 with one longer arm
}
data = {}
for name, points in {**boxes, **trees}.items():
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
        sign = dict(zip(others, signs))
        model = glc.model(cell, spin=0.5)
        for i, j in bonds:
            # S_i = 2Sᶻ_i for a spin 1/2, so -J_ij S_i S_j is -4 J_ij Sᶻ_i Sᶻ_j.
            model.add_exchange(sites[i], sites[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign.get((i, j), 1)]])

        # Γ_3 and Γ_4 are compared through w⁴ = tanh⁸K. For the boxes, order 9 determines
        # log Z and the correlations completely (see compare.py).
        calc = glc.high_temperature(model, order=9 if name in boxes else 8,
                                    algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor(S)
        result = calc.run()
        data[name].append({
            "log Z": [str(c) for c in result.log_partition().coefficients],  # per site
            "correlations": [[i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]]
                             for i, j in combinations(range(N), 2)]})

with open("result.json", "w") as f:
    json.dump(data, f)
