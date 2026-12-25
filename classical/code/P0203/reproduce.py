"""Ferer, Phys. Rev. B 18, 6265 (1978), Table IV.

Ising antiferromagnet on the triangular lattice, Eq. (1),
    βH = K Σ_<ij> σ_i σ_j - Σ_i h_i σ_i,  σ = ±1.
The sublattices A, B and C feel the fields h + h_s, h - h_s and h. High-temperature series for
ln Z per site and for the staggered susceptibility χ_s = ∂²(ln Z)/∂h_s², both at h_s = 0.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

cell = glc.unit_cell([3/2, sqrt(3)/2], [0, sqrt(3)])
for position in ([0, 0], [1, 0], [1/2, sqrt(3)/2]):  # sublattices A, B, C
    cell.add_site(position)

data = {}
# With h = rK the coefficient of Kⁿ collects the terms Kⁿ⁻ʲ hʲ of a series in K and h, so it is
# a polynomial in r². Five values of r separate the terms (see compare.py).
for r in [1, 2, 3, 4, 5]:
    model = glc.model(cell, spin=glc.classical_ising(), field=[0, 0, r])
    model.add_exchange(glc.neighbours(cell), 1)
    # The order counts two powers of K that belong to h_s, so 10 gives χ_s through eight
    # powers of K and h together. The paper goes to K⁷ with up to 16 powers of M.
    calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
    calc.add_observable("stag", glc.spin("z", weights=[1, -1, 0]))
    result = calc.run(threads=8)
    data[r] = {"ln Z": [str(c) for c in result.log_partition().coefficients],
               "chi_s": [str(c) for c in result.susceptibility("stag").coefficients[1:]]}

with open("result.json", "w") as f:
    json.dump(data, f)
