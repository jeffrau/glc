"""Singh and Chakravarty, J. Appl. Phys. 61, 4095 (1987), Eq. (7).

Ising spin glass on the simple cubic lattice, Eq. (1), with S_i = ±1,
    -βH = Σ_<ij> J_ij S_i S_j,  J_ij = J/kT or -J/kT with equal probability.
The paper writes ±J for J_ij, but its w has J/kT.
The series for χ' = (1/N) Σ_ij [<S_i S_j>²]² is in w = tanh²(J/kT), here through w⁷.
The paper goes to w¹⁷.

The square brackets average over the signs. GLC does not average over disorder, so the
lattice is built up from star graphs, as in the paper (see compare.py). These are the
graphs that do not fall apart when one site is removed. Only even powers of tanh J_ij
survive the average, so a graph with n bonds starts at wⁿ. Through w⁷ there are four:
a bond, a square, a ring of six bonds, and two squares with a common bond.
GLC gives all correlations <S_i S_j> on each of them.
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
        data[name].append([[i, j, [str(c) for c in result.connected_correlation(("S", i), ("S", j))]]
                           for i, j in combinations(range(n), 2)])

with open("result.json", "w") as f:
    json.dump(data, f)
