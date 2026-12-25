"""Camp and Van Dyke, Phys. Rev. B 11, 2579 (1975), Table I.

Spin-s Ising model with nearest-neighbour coupling, Eq. (2.1) with W = 0,
    H = -J Σ_<ij> S_i S_j,  K = J/kT,
where S takes the values -s, -s+1, ..., s with equal weight. This K is K(s) in the paper.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# Highest order in K for s = 1/2, 1 and 3/2, and the lattice vectors. The table goes to K^10.
lattices = {
    "bcc": ([10, 10, 10], [-1, 1, 1], [1, -1, 1], [1, 1, -1]),
    "fcc": ([None, 8, 8], [0, 1, 1], [1, 0, 1], [1, 1, 0]),
    "sc": ([10, 10, 10], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "sq": ([14, 10, 10], [1, 0], [0, 1]),
    "tri": ([10, 10, 10], [1, 0], [1/2, sqrt(3)/2]),
}
data = {}
for lattice, (orders, *vectors) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for s, order in zip((1/2, 1, 3/2), orders):
        if order is None:
            continue
        # S is the component Sᶻ of a quantum spin. It commutes with H.
        model = glc.model(cell, spin=s)
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_static_structure_factor({"S": glc.spin("z")})
        chi = calc.run(threads=8).variance("S").coefficients  # Σ_r <S_0 S_r>
        data[f"{lattice}{int(2*s)}"] = [str(c) for c in chi]

# Spin 1/2 on the fcc lattice goes further with signs, S = σ/2 and H = -J Σ_<ij> σ_i σ_j.
# The order counts two powers of 1/T that belong to the field, so 16 gives K^14.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
calc = ex.renormalized_high_temperature(model, order=16, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
chi = calc.run(threads=8).susceptibility("spin").coefficients
data["fcc1"] = [str(c) for c in chi[1:]]  # Σ_r <σ_0 σ_r>

with open("result.json", "w") as f:
    json.dump(data, f)
