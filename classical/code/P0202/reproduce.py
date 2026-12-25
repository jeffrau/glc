"""Katsura, Yazaki and Takaishi, Can. J. Phys. 55, 1648 (1977), Tables 1–6.

Ising model in a magnetic field on six lattices,
    Z = Σ exp(K Σ_<ij> σ_i σ_j + C Σ_i σ_i),  σ = ±1,  K = J/2kT,  C = mH/kT,
where J is the energy cost of a pair of opposite neighbours and H is the field.
High-temperature series for ln Z per site, in powers of both K and C.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

# Lattice vectors, sites, and the highest total power of K and C.
lattices = {
    "square": ([[1, 0], [0, 1]], [[0, 0]], 24),
    "simple cubic": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]], 22),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]], 20),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [[0, 0, 0]], 16),
    "diamond": ([[0, 2, 2], [2, 0, 2], [2, 2, 0]], [[0, 0, 0], [1, 1, 1]], 16),
    "triangular": ([[1, 0], [1/2, sqrt(3)/2]], [[0, 0]], 19),
}
data = {}
for name, (vectors, sites, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)

    # Only even powers of the field occur.
    # The square, simple cubic and triangular lattices have more clusters than the
    # default limit of 100,000.
    calc = ex.renormalized_high_temperature(model, order=order, field_order=order - order % 2,
                                            arithmetic="rational",
                                            limits={"max_clusters": 9_000_000})
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    # ∂ⁿ(ln Z)/∂Cⁿ at C = 0 as a series in K. GLC's series starts with n powers of 1/T
    # for the field.
    data[name] = {0: [str(c) for c in result.log_partition().coefficients]}
    for n in range(2, order+1, 2):
        data[name][n] = [str(c) for c in result.field_derivative("σ", n).coefficients[n:]]

with open("result.json", "w") as f:
    json.dump(data, f)
