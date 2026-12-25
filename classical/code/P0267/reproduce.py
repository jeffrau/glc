"""Rapaport, J. Phys. C 5, 1830 (1972), Sec. 4. Ising ferromagnet with fixed random impurities.

Face-centred cubic lattice with
    ℋ = -J Σ_<ij> σ_i σ_j - μ0 H Σ_i σ_i,  σ = ±1.
Impurities remove a random fraction 1 - p of the bonds, or of the spins. The susceptibility is averaged
over their positions and expanded in w = tanh(J/kT).

As in the paper, Eq. (4.10), the average is a sum over connected graphs placed on the lattice. A graph
with n bonds starts at wⁿ. Here all graphs with up to five bonds give the series through w⁵. The paper
goes to w¹⁰. GLC gives the susceptibility of each graph in powers of K = J/kT, and compare.py does the sum.
"""
import json
from itertools import combinations, permutations
import glc
import glc.experimental as ex

def standard(bonds):
    """A list of bonds that does not depend on how the sites of the graph are numbered."""
    n = 1 + max(max(bond) for bond in bonds)
    return min(sorted(sorted([p[i], p[j]]) for i, j in bonds) for p in permutations(range(n)))

# Start from a single bond and add one bond at a time, in every possible way.
graphs = [[[0, 1]]]
for bonds in graphs:  # The list grows during the loop.
    if len(bonds) == 5:
        break
    n = 1 + max(max(bond) for bond in bonds)
    for i, j in combinations(range(n + 1), 2):  # j = n is a new site.
        if [i, j] not in bonds:
            larger = standard(bonds + [[i, j]])
            if larger not in graphs:
                graphs.append(larger)

data = []
for bonds in graphs:
    model = glc.model()
    spins = [model.add_spin(glc.classical_ising()) for _ in range(1 + max(max(bond) for bond in bonds))]
    for i, j in bonds:
        model.add_exchange(spins[i], spins[j], [0], -1)
    # The order counts two powers of 1/T that belong to the field, so 7 gives K⁵.
    calc = ex.renormalized_high_temperature(model, order=7, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    chi = calc.run().susceptibility("spin", per="cell").coefficients[1:]
    data.append({"bonds": bonds, "T chi": [str(c) for c in chi]})

with open("result.json", "w") as f:
    json.dump(data, f)
