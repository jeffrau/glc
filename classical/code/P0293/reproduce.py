"""Hellmund and Janke, Comput. Phys. Commun. 147, 435 (2002), Fig. 1.

Ising model with diluted bonds on the simple cubic lattice. This is the Potts model of Eqs. (1) and
(7) with q = 2 states,
    H = -Σ_<ij> J_ij δ(S_i, S_j),
where J_ij is zero with probability p and J0 otherwise. In terms of signs σ = ±1 the energy of an
occupied bond is -(J0/2) σ_i σ_j and a constant. The series are in v = tanh K, K = J0/2kT.

1. The susceptibility without dilution through v¹⁹, as in the figure.
2. The correlations of six sites joined by two squares that share an edge, for each choice of
   occupied bonds. They give the susceptibility of the diluted lattice through v⁷ (see compare.py).
   The figure goes to v¹⁹.
"""
import json
from itertools import combinations
import glc
import glc.experimental as ex

# 1. No dilution.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
# The order counts two powers of K that belong to the field, so 21 gives the susceptibility
# through K¹⁹.
calc = ex.renormalized_high_temperature(model, order=21, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
chi = calc.run(threads=8).susceptibility("spin").coefficients

# 2. Two squares. Sites 0-1-2 and 3-4-5 are the long sides and 1-4 is the shared edge.
bonds = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
pairs = list(combinations(range(6), 2))
# The cluster is one cell of a chain with no bonds between cells.
cell = glc.unit_cell([6])
sites = [cell.add_site([i]) for i in range(6)]
spins = {str(i): glc.spin("z", weights=[2 if j == i else 0 for j in range(6)]) for i in range(6)}
clusters = []
for n in range(1, len(bonds) + 1):
    for occupied in combinations(bonds, n):
        model = glc.model(cell, spin=0.5)
        for i, j in occupied:  # σ = 2Sᶻ for a spin 1/2, so -σ_i σ_j is -4 Sᶻ_i Sᶻ_j.
            model.add_exchange(sites[i], sites[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
        # Of GLC's algorithms, abstract_graphs gives the correlations as exact fractions.
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor(spins)
        result = calc.run()
        clusters.append({"bonds": occupied, "correlations": [
            [i, j, [str(c) for c in result.connected_correlation(str(i), str(j), [0])]] for i, j in pairs]})

with open("result.json", "w") as f:
    json.dump({"T chi": [str(c) for c in chi[1:]], "clusters": clusters}, f)
