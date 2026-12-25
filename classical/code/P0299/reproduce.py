"""Singh and Young, Phys. Rev. E 96, 012127 (2017), Eq. (5) and the supplemental series.

Ising spin glass in a uniform field h on the d-dimensional hypercubic lattice, Eq. (1),
    H = -Σ_<ij> J_ij S_i S_j - h Σ_i S_i,  S_i = ±1,
where each J_ij is J or -J with equal probability.
The paper expands the spin glass susceptibility in w = tanh²(J/T) at fixed u = tanh²(h/T).

compare.py builds the series through w⁴ from open clusters with up to four bonds. The paper goes
to w¹⁰. Here GLC gives <S_i S_j> of each cluster without the field, in powers of K = J/T, as
exact fractions. compare.py adds the field exactly.

Turning S_i into -S_i changes the sign of every bond at site i. So all bonds can be taken as J,
except that a closed square also needs the case with one bond -J.
"""
import json
from itertools import combinations
import glc

clusters = {
    "bond": [(0, 1)],
    "path of 2": [(0, 1), (1, 2)],
    "path of 3": [(0, 1), (1, 2), (2, 3)],
    "star of 3": [(0, 1), (0, 2), (0, 3)],
    "path of 4": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "branched": [(0, 1), (0, 2), (0, 3), (1, 4)],
    "star of 4": [(0, 1), (0, 2), (0, 3), (0, 4)],
    "square": [(0, 1), (1, 2), (2, 3), (0, 3)],
}
data = {}
for name, bonds in clusters.items():
    N = max(max(bond) for bond in bonds) + 1
    # The cluster is one cell of a chain with no bonds between cells.
    cell = glc.unit_cell([N])
    sites = [cell.add_site([i]) for i in range(N)]
    S = {str(i): glc.spin("z", weights=[2 if j == i else 0 for j in range(N)]) for i in range(N)}

    data[name] = {"bonds": bonds, "correlations": {}}
    for last in ([1, -1] if name == "square" else [1]):  # sign of the last bond
        model = glc.model(cell, spin=0.5)
        for i, j in bonds:
            # S_i = 2Sᶻ_i for a spin 1/2, so -J S_i S_j is -4J Sᶻ_i Sᶻ_j.
            sign = last if (i, j) == bonds[-1] else 1
            model.add_exchange(sites[i], sites[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign]])
        # K⁸ gives w⁴. Exact correlations need this algorithm.
        calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor(S)
        result = calc.run()
        data[name]["correlations"][last] = [
            [i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]]
            for i, j in combinations(range(N), 2)]

with open("result.json", "w") as f:
    json.dump(data, f)
