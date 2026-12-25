"""Rapaport, J. Phys. C 10, L543 (1977), Tables 1 and 2. Ising model with random signs of the exchange.

Body-centred cubic lattice, Eqs. (1) and (2),
    ℋ = -Σ_<ij> J_ij s_i s_j - H Σ_i s_i,  s = ±1,
where J_ij is J with probability p and -J with probability 1 - p. The paper expands the averaged
susceptibility χ and χ⁽²⁾ = ∂²χ/∂H² in w = tanh(J/T).

As in the paper, the average is a sum over connected graphs placed on the lattice. A graph with n bonds
starts at wⁿ. Here graphs with up to four bonds give the series through w⁴. The paper goes to w¹² for χ
and w¹¹ for χ⁽²⁾. The lattice has no triangles, which leaves the eight graphs below. GLC gives both
derivatives of each graph in powers of K = J/T, for every choice of the signs.
"""
import json
from itertools import product
import glc
import glc.experimental as ex

graphs = {
    "bond": [(0, 1)],
    "path of two": [(0, 1), (1, 2)],
    "path of three": [(0, 1), (1, 2), (2, 3)],
    "star of three": [(0, 1), (0, 2), (0, 3)],
    "path of four": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "star of three with one longer arm": [(0, 1), (0, 2), (0, 3), (3, 4)],
    "star of four": [(0, 1), (0, 2), (0, 3), (0, 4)],
    "square": [(0, 1), (1, 2), (2, 3), (0, 3)],
}
data = {}
for name, bonds in graphs.items():
    runs = []
    for signs in product([1, -1], repeat=len(bonds)):
        model = glc.model()
        spins = [model.add_spin(glc.classical_ising()) for _ in range(1 + max(max(bond) for bond in bonds))]
        for (i, j), sign in zip(bonds, signs):
            model.add_exchange(spins[i], spins[j], [0], -sign)
        # The order counts four powers of 1/T that belong to the field, so 8 gives K⁴.
        calc = ex.renormalized_high_temperature(model, order=8, field_order=4, arithmetic="rational")
        calc.add_observable("s", glc.spin("z"))
        result = calc.run()
        # Derivatives of ln Z with respect to H/T. These are Tχ and T³χ⁽²⁾.
        second, fourth = (result.field_derivative("s", m, per="cell").coefficients[m:] for m in (2, 4))
        runs.append({"signs": signs, "second": [str(c) for c in second[:5]], "fourth": [str(c) for c in fourth]})
    data[name] = {"bonds": bonds, "runs": runs}

with open("result.json", "w") as f:
    json.dump(data, f)
