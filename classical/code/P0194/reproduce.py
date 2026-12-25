"""Gaunt and Baker, Phys. Rev. B 1, 1184 (1970), Appendix.

Ising ferromagnet in a magnetic field on six lattices, each bond counted once,
    H = -J Σ_<ij> σ_i σ_j - mH Σ_i σ_i,  σ = ±1.
High-temperature series in both K = J/kT and h = mH/kT for the field derivatives of ln Z per site.
The paper gives the field as a function of the magnetization (see compare.py).
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# Primitive vectors, sites and the highest total power of K and h. The coefficient of
# vⁿ M²ᵏ in the paper needs total power n + 2k + 2.
lattices = {
    "sq": ([[1, 0], [0, 1]], [[0, 0]], 24),
    "t": ([[1, 0], [1/2, sqrt(3)/2]], [[0, 0]], 19),
    "d": ([[0, 2, 2], [2, 0, 2], [2, 2, 0]], [[0, 0, 0], [1, 1, 1]], 16),
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]], 22),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]], 20),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [[0, 0, 0]], 16),
}

data = {}
for name, (vectors, sites, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # ln Z is even in h. The square, triangular and simple cubic lattices need more
    # graphs than the default limit of 100,000, up to 3.1 million.
    calc = ex.renormalized_high_temperature(model, order=order, field_order=order//2*2,
                                            arithmetic="rational", limits={"max_clusters": 4_000_000})
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)

    # ∂ʲ(ln Z)/∂hʲ at h = 0 as a series in K. The first j powers of 1/T belong to the field.
    data[name] = {j: [str(c) for c in result.field_derivative("σ", j).coefficients[j:]]
                  for j in range(2, order+1, 2)}

with open("result.json", "w") as f:
    json.dump(data, f)
