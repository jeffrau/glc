"""Rapaport, J. Phys. C 5, 2813 (1972), Tables A1-A4. Ising ferromagnet with fixed random impurities.

Face-centred cubic lattice with
    ℋ = -J Σ_<ij> σ_i σ_j - μ0 H Σ_i σ_i,  σ = ±1.
Impurities remove a random fraction 1 - p of the bonds, or of the spins. ln Z is averaged over their
positions. Two expansions are calculated, with w = tanh K and K = J/kT:
  - the susceptibility in powers of p at fixed w, Eq. (2.1), through p⁴ for bonds and p³ for sites.
    The paper goes to p⁸ and p⁶.
  - the fourth field derivative of ln Z in powers of w at fixed p, Eq. (3.5), through w⁴.
    The paper goes to w⁸.
"""
import json
from itertools import combinations, permutations
from math import atanh
import glc
import glc.experimental as ex

# Susceptibility. A cluster of n bonds is complete with probability pⁿ, so the coefficient of pⁿ is the
# contribution of the clusters with n bonds to the lattice without impurities. The same holds for clusters
# of sites. A numerical linked cluster expansion gives these contributions.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])  # J = 1, σ = 2Sᶻ
w = [0.11, 0.3, 0.5, 0.7, 0.9, 1]
K = [atanh(x) for x in w[:-1]] + [25]  # w = 1 is zero temperature. K = 25 gives 1 - w = 4·10⁻²².

data = {"w": w}
for impurities, clusters in [("bond", glc.bonds()), ("site", glc.sites())]:
    calc = glc.nlce(model, expansion=clusters, order=4, betas=K)
    calc.add_static_structure_factor({"sigma": glc.spin([0, 0, 2])})
    chi = calc.run().variance("sigma")
    # {size of the clusters: contribution at each w}
    data[impurities] = dict(zip(chi.orders, chi.increments))

# Fourth derivative. A connected graph with n bonds starts at wⁿ, so graphs with up to four bonds give the
# series through w⁴. GLC gives the derivative for each graph in powers of K. compare.py does the sum.
def standard(bonds):
    """A list of bonds that does not depend on how the sites of the graph are numbered."""
    n = 1 + max(max(bond) for bond in bonds)
    return min(sorted(sorted([p[i], p[j]]) for i, j in bonds) for p in permutations(range(n)))

# Start from a single bond and add one bond at a time, in every possible way.
graphs = [[[0, 1]]]
for bonds in graphs:  # The list grows during the loop.
    if len(bonds) == 4:
        break
    n = 1 + max(max(bond) for bond in bonds)
    for i, j in combinations(range(n + 1), 2):  # j = n is a new site.
        if [i, j] not in bonds:
            larger = standard(bonds + [[i, j]])
            if larger not in graphs:
                graphs.append(larger)

data["graphs"] = []
for bonds in graphs:
    model = glc.model()
    spins = [model.add_spin(glc.classical_ising()) for _ in range(1 + max(max(bond) for bond in bonds))]
    for i, j in bonds:
        model.add_exchange(spins[i], spins[j], [0], -1)
    # The order counts four powers of 1/T that belong to the field, so 8 gives K⁴.
    calc = ex.renormalized_high_temperature(model, order=8, field_order=4, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    fourth = calc.run().field_derivative("spin", 4, per="cell").coefficients[4:]
    data["graphs"].append({"bonds": bonds, "fourth derivative": [str(c) for c in fourth]})

with open("result.json", "w") as f:
    json.dump(data, f)
