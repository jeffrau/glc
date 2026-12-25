"""Palmer and Bantilan, J. Phys. C 18, 171 (1985), Table 1 and Eqs. (2) and (4).

Diluted Ising spin glass on the hypercubic lattice in d dimensions. The paper does not write
the Hamiltonian. With S_i = ±1 and the usual sign,
    H = -Σ_<ij> J_ij S_i S_j,  J_ij = J, -J or 0 with probability c/2, c/2 and 1 - c.
The paper corrects five terms in the tenth-order series of Ditzian and Kadanoff,
Phys. Rev. B 19, 4631 (1979), Table II. That table holds for any symmetric law of J_ij.

The series is for the average of <S_i S_j>² over the bonds. GLC does not average over
disorder, so the lattice is built up from star graphs (see compare.py). These are the
graphs that do not fall apart when one site is removed. Only even powers of tanh(J_ij/kT)
survive the average, so a graph with n bonds starts at order n. There are nine with up to
nine bonds. GLC gives ln Z and all correlations <S_i S_j> on each of them.
"""
import json
from itertools import combinations, product
import glc

# The sites are numbered along a chain 0-1-2-... of bonds. The other bonds are listed.
graphs = {
    "bond": (2, []),
    "square": (4, [(0, 3)]),
    "ring of six": (6, [(0, 5)]),
    "two squares": (6, [(0, 5), (0, 3)]),
    "ring of eight": (8, [(0, 7)]),
    "square and ring of six, two common bonds": (7, [(0, 3), (1, 6)]),
    "square and ring of six, one common bond": (8, [(0, 7), (0, 3)]),
    "three paths of three bonds": (8, [(0, 5), (2, 7)]),
    "three faces of a cube": (7, [(0, 3), (1, 6), (2, 5)]),
}
data = {}
for name, (n, others) in graphs.items():
    runs = []
    # Reversing a spin changes the sign of all its bonds. This makes every chain bond
    # positive, so only the signs of the other bonds matter.
    for signs in product([1, -1], repeat=len(others)):
        model = glc.model()
        spins = [model.add_spin(0.5, [i/n]) for i in range(n)]
        bonds = [(i, i+1, 1) for i in range(n-1)] + [(i, j, s) for (i, j), s in zip(others, signs)]
        for i, j, sign in bonds:
            model.add_exchange(spins[i], spins[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign]])

        # Exact series in K = J/kT. Order nine is enough, because Z and Z <S_i S_j> on a graph
        # with nine bonds are polynomials of degree nine in tanh K, apart from a power of cosh K.
        calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor({"S": glc.spin([0, 0, 2])})  # S = 2Sᶻ
        result = calc.run()
        runs.append({
            "signs": signs,
            "log Z": [str(c) for c in result.log_partition(per="cell").coefficients],  # without ln 2
            "pairs": [[i, j, [str(c) for c in result.connected_correlation(("S", i), ("S", j))]]
                      for i, j in combinations(range(n), 2)]})
    data[name] = {"sites": n, "other bonds": others, "runs": runs}

with open("result.json", "w") as f:
    json.dump(data, f)
