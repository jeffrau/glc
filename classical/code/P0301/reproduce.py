"""Placke and Breuckmann, Phys. Rev. E 107, 024125 (2023), Eq. (30).

Random-bond Ising model on the {5,5} tiling of the hyperbolic plane, five pentagons around each
site, Eqs. (14)-(15):
    H = Σ_<ij> J_ij σ_i σ_j,  σ_i = ±1,
where J_ij is 1 (antiferromagnetic) with probability p and -1 (ferromagnetic) with probability 1 - p.
The paper expands the inverse susceptibility in w = v², v = tanh β, at fixed α = (1 - 2p)/v.

Through w⁵ it needs only a single bond and a single pentagon (see compare.py). The correlation
across a bond is ±v. GLC gives <σ_i σ_j> of a pentagon in powers of β, as exact fractions.

Turning σ_i into -σ_i changes the sign of both bonds at site i. So only two cases are needed: all
bonds ferromagnetic, and one bond antiferromagnetic.
"""
import json
from itertools import combinations
import glc

# The pentagon is one cell of a chain with no bonds between cells.
cell = glc.unit_cell([5])
sites = [cell.add_site([i]) for i in range(5)]
# σ_i = 2Sᶻ_i for a spin 1/2.
spins = {str(i): glc.spin("z", weights=[2 if j == i else 0 for j in range(5)]) for i in range(5)}

data = {}
for name, last in [("ferromagnetic", -1), ("one antiferromagnetic", 1)]:
    model = glc.model(cell, spin=0.5)
    for i in range(5):
        J = last if i == 4 else -1
        model.add_exchange(sites[i], sites[(i+1) % 5], [0], [[0, 0, 0], [0, 0, 0], [0, 0, 4*J]])
    # β^10 gives w⁵. Exact correlations need this algorithm.
    calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor(spins)
    result = calc.run()
    data[name] = [[i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]]
                  for i, j in combinations(range(5), 2)]

with open("result.json", "w") as f:
    json.dump(data, f)
