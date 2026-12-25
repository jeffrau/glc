"""Singh and Chakravarty, Phys. Rev. B 36, 559 (1987), Table I, Eq. (3.5) and
the series for F₁/N after Eq. (3.6).

Ising spin glass on hypercubic lattices in d = 2, 3 and 4, Eq. (3.1), with S_i = ±1,
    -βH = Σ_<ij> J_ij S_i S_j,  J_ij = J/kT or -J/kT with equal probability.
Eq. (3.2) writes ±J for J_ij, but the paper's w has J/kT.
The series are in w = tanh²(J/kT), here through w⁷. The paper goes to w¹⁵ or beyond.

The paper needs averages over the signs such as [<S_i S_j>²]. GLC does not average over
disorder, so the lattice is built up from star graphs, as in the paper (see compare.py).
These are the graphs that do not fall apart when one site is removed. Only even powers of
tanh J_ij survive the average, so a graph with n bonds starts at wⁿ. Through w⁷ there are
four: a bond, a square, a ring of six bonds, and two squares with a common bond.
GLC gives all correlations <S_i S_j> on each of them. Those on the bonds also give ln Z.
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
}
data = {}
for name, (n, others) in graphs.items():
    data[name] = []
    # Reversing a spin changes the sign of all its bonds. This makes every chain bond
    # positive, so only the signs of the other bonds matter.
    for signs in product([1, -1], repeat=len(others)):
        model = glc.model()
        spins = [model.add_spin(0.5, [i/n]) for i in range(n)]
        bonds = [(i, i+1, 1) for i in range(n-1)] + [(i, j, s) for (i, j), s in zip(others, signs)]
        for i, j, sign in bonds:
            model.add_exchange(spins[i], spins[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign]])

        # Exact series in K = J/kT. <S_i S_j> starts at K or later, so K¹³ gives its square through
        # w⁷. With bonds of both signs there are more graphs than the default limit of 100,000.
        calc = glc.high_temperature(model, order=13, algorithm="abstract_graphs",
                                    arithmetic="rational", limits={"max_clusters": 5_000_000})
        calc.add_static_structure_factor({"S": glc.spin([0, 0, 2])})  # S = 2Sᶻ
        result = calc.run()
        data[name].append({
            "bonds": bonds,
            "pairs": [[i, j, [str(c) for c in result.connected_correlation(("S", i), ("S", j))]]
                      for i, j in combinations(range(n), 2)]})

with open("result.json", "w") as f:
    json.dump(data, f)
