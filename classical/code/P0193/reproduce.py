"""Dalton and Wood, J. Math. Phys. 10, 1271 (1969), Appendix D.

Ising model with first- and second-neighbour exchange on five lattices, Eq. (1) in zero field,
    H = -2J1 Σ_<ij> σ_i σ_j - 2J2 Σ_<<ij>> σ_i σ_j,  σ = 2Sᶻ = ±1.
High-temperature series in K1 = 2J1/kT for ln Z and the susceptibility per site, at eight
ratios J2/J1. They determine the double series in K1 and K2 = 2J2/kT (see compare.py).
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

lattices = {  # primitive vectors
    "sq": [[1, 0], [0, 1]],
    "tri": [[1, 0], [1/2, sqrt(3)/2]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    data[name] = {"ln Z": [], "chi": []}
    # Order n is a polynomial of degree n in J2/J1. The paper stops at degree 7, so 8 ratios are enough.
    for ratio in range(1, 9):
        model = glc.model(cell, spin=glc.classical_ising())
        model.add_exchange(glc.neighbours(cell), -1)  # Energy in units of 2J1.
        model.add_exchange(glc.neighbours(cell, shell=2), -ratio)

        # The order counts two powers of 1/T that belong to the field,
        # so 8 gives the susceptibility through K1⁶.
        calc = ex.renormalized_high_temperature(model, order=8, arithmetic="rational")
        calc.add_observable("σ", glc.spin("z"))
        result = calc.run(threads=8)
        # The constant term leaves out ln 2.
        data[name]["ln Z"].append([str(c) for c in result.log_partition().coefficients])
        # Drop the factor 1/T to get kTχ/m² = Σ_r <σ_0 σ_r>.
        data[name]["chi"].append([str(c) for c in result.susceptibility("σ").coefficients[1:]])

with open("result.json", "w") as f:
    json.dump(data, f)
